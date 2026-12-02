#include "metal/abi/ManifoldHyperConnection.h"
#include <metal_stdlib>
using namespace metal;

kernel void manifold_hyper_enter(device const bfloat *input [[buffer(0)]], device float *streams [[buffer(1)]],
 constant ManifoldHyperParams &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  uint d = g.y * MANIFOLD_HYPER_THREADS + t;
  if (g.x >= p.rows || d >= p.hidden) return;
  float v = float(input[ulong(g.x) * p.hidden + d]);
  for (uint s = 0; s < p.streams; ++s) streams[(ulong(g.x) * p.streams + s) * p.hidden + d] = v;
}

// A row's route, a threadgroup a row: each thread sums its float4s' squares and their dots with every router row in
// one pass, simd_sum then the simdgroups' partials give the totals, and the logits are scale * dot + bias (the
// router's input is the row times scale). One pass and one barrier: a reduction tree per coefficient, a barrier a
// level, took 192 us a call of 8 rows on an M1 Max (18.4 ms of an 85 ms SenseNova-Loop cycle).
template <uint S>
kernel void manifold_hyper_route(device const float *streams [[buffer(0)]], device const float *weight [[buffer(1)]],
 device const float *bias [[buffer(2)]], device bfloat *branch [[buffer(3)]], device float *coeff [[buffer(4)]],
 constant ManifoldHyperParams &p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
 uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint C = 2 * S + S * S, Sums = 1 + C, Groups = MANIFOLD_HYPER_THREADS / 32;
  threadgroup float partial[Groups][Sums];
  threadgroup float pre[S];
  const uint width = p.hidden * S, quads = width / 4;
  device const float4 *x = reinterpret_cast<device const float4 *>(streams + ulong(row) * width);
  device const float4 *w = reinterpret_cast<device const float4 *>(weight);
  float acc[Sums];
  for (uint k = 0; k < Sums; ++k) acc[k] = 0.0f;
  for (uint i = tid; i < quads; i += MANIFOLD_HYPER_THREADS) {
    const float4 v = x[i];
    acc[0] += dot(v, v);
#pragma unroll
    for (uint c = 0; c < C; ++c) acc[1 + c] += dot(v, w[ulong(c) * quads + i]);
  }
#pragma unroll
  for (uint k = 0; k < Sums; ++k) {
    const float total = simd_sum(acc[k]);
    if (lane == 0) partial[sg][k] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float sum[Sums];
    for (uint k = 0; k < Sums; ++k) {
      sum[k] = 0.0f;
      for (uint g = 0; g < Groups; ++g) sum[k] += partial[g][k];
    }
    const float scale = rsqrt(sum[0] / float(width) + 1e-6f);
    float matrix[S * S];
    device float *out = coeff + ulong(row) * (S + S * S);
    for (uint c = 0; c < C; ++c) {
      const float z = scale * sum[1 + c] + bias[c];
      if (c < S) pre[c] = 1.0f / (1.0f + exp(-z));
      else if (c < 2 * S) out[c - S] = 2.0f / (1.0f + exp(-z));
      else matrix[c - 2 * S] = z;
    }
    // Log-space Sinkhorn, rows then columns, as the reference (sensenova_loop.py sinkhorn).
    for (uint it = 0; it < p.iterations; ++it) {
      for (uint i = 0; i < S; ++i) {
        float m = -INFINITY, total = 0.0f;
        for (uint j = 0; j < S; ++j) m = max(m, matrix[i * S + j]);
        for (uint j = 0; j < S; ++j) total += exp(matrix[i * S + j] - m);
        const float norm = m + log(total);
        for (uint j = 0; j < S; ++j) matrix[i * S + j] -= norm;
      }
      for (uint j = 0; j < S; ++j) {
        float m = -INFINITY, total = 0.0f;
        for (uint i = 0; i < S; ++i) m = max(m, matrix[i * S + j]);
        for (uint i = 0; i < S; ++i) total += exp(matrix[i * S + j] - m);
        const float norm = m + log(total);
        for (uint i = 0; i < S; ++i) matrix[i * S + j] -= norm;
      }
    }
    for (uint i = 0; i < S * S; ++i) out[S + i] = exp(matrix[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *rows = streams + ulong(row) * width;
  for (uint d = tid; d < p.hidden; d += MANIFOLD_HYPER_THREADS) {
    float sum = 0.0f;
#pragma unroll
    for (uint s = 0; s < S; ++s) sum += pre[s] * rows[s * p.hidden + d];
    branch[ulong(row) * p.hidden + d] = bfloat(sum);
  }
}

#define MANIFOLD_HYPER_ROUTE(S)                                                                                       \
  template [[host_name("manifold_hyper_route_s" #S)]] kernel void manifold_hyper_route<S>(                           \
      device const float *, device const float *, device const float *, device bfloat *, device float *,            \
      constant ManifoldHyperParams &, uint, uint, uint, uint);
MANIFOLD_HYPER_ROUTE(1)
MANIFOLD_HYPER_ROUTE(2)
MANIFOLD_HYPER_ROUTE(3)
MANIFOLD_HYPER_ROUTE(4)
#undef MANIFOLD_HYPER_ROUTE

kernel void manifold_hyper_merge(device float *streams [[buffer(0)]], device const bfloat *output [[buffer(1)]],
 device const float *coeff [[buffer(2)]], constant ManifoldHyperParams &p [[buffer(3)]],
 uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  uint d = g.y * MANIFOLD_HYPER_THREADS + t;
  if (g.x >= p.rows || d >= p.hidden) return;
  device float *x = streams + ulong(g.x) * p.streams * p.hidden + d;
  device const float *c = coeff + ulong(g.x) * (p.streams + p.streams * p.streams);
  float old[MANIFOLD_HYPER_MAX_STREAMS];
  for (uint s = 0; s < p.streams; ++s) old[s] = x[s * p.hidden];
  float y = float(output[ulong(g.x) * p.hidden + d]);
  for (uint i = 0; i < p.streams; ++i) {
    float v = c[i] * y;
    for (uint j = 0; j < p.streams; ++j) v += c[p.streams + i * p.streams + j] * old[j];
    x[i * p.hidden] = v;
  }
}

kernel void manifold_hyper_leave(device const float *streams [[buffer(0)]], device bfloat *output [[buffer(1)]],
 constant ManifoldHyperParams &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  uint d = g.y * MANIFOLD_HYPER_THREADS + t;
  if (g.x >= p.rows || d >= p.hidden) return;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += streams[(ulong(g.x) * p.streams + s) * p.hidden + d];
  output[ulong(g.x) * p.hidden + d] = bfloat(sum / float(p.streams));
}
