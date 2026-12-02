#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/ops/ManifoldHyperConnection.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace splash;
namespace {
uint16_t bf16(float v) { uint32_t u; std::memcpy(&u, &v, 4); u += 0x7fff + ((u >> 16) & 1); return uint16_t(u >> 16); }
float f32(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }
template<class T> metal::MetalBuffer upload(metal::MetalBackend &b, const std::vector<T> &v) {
  auto out = b.allocateBuffer(v.size() * sizeof(T), metal::BufferStorage::Shared, "manifold-test");
  std::memcpy(out.contents(), v.data(), v.size() * sizeof(T)); return out;
}
void run(metal::MetalBackend &b, metal::CommandGraph &g) { (void)b.submitCommandAsync(g.dispatches()).wait(); }
void check(bool ok) { if (!ok) throw std::runtime_error("manifold reference mismatch"); }
void test(metal::MetalBackend &backend, uint32_t rows) {
  constexpr uint32_t H = 4096, S = 2, W = H * S, C = 8;
  const ops::ManifoldHyperShape shape{H, S, 20};
  std::mt19937 rng(883 + rows); std::normal_distribution<float> random(0, 1);
  std::vector<float> x(rows * W), weight(C * W), bias(C), original;
  std::vector<uint16_t> y(rows * H), enter(rows * H);
  for (auto &v : x) v = random(rng);
  for (uint32_t d = 0; d < H; ++d) x[H + d] = -x[d] + 1e-5f;
  for (auto &v : weight) v = random(rng) * 0.008f;
  for (auto &v : bias) v = random(rng);
  bias[4] = 30; bias[5] = -30; bias[6] = -25; bias[7] = 25;
  for (auto &v : y) v = bf16(random(rng));
  for (auto &v : enter) v = bf16(random(rng));
  original = x;
  auto streams = upload(backend, x), weights = upload(backend, weight), biases = upload(backend, bias);
  auto branch = upload(backend, y), coeff = upload(backend, std::vector<float>(rows * 6));
  auto output = upload(backend, y), input = upload(backend, enter), leave = upload(backend, y);
  metal::CommandGraph graph;
  ops::ManifoldHyperConnection::addRoute(graph, streams, {weights, biases}, branch, coeff, shape, rows);
  ops::ManifoldHyperConnection::addMerge(graph, streams, output, coeff, shape, rows);
  ops::ManifoldHyperConnection::addLeave(graph, streams, leave, shape, rows);
  run(backend, graph);
  auto *b = static_cast<uint16_t *>(branch.contents()); auto *c = static_cast<float *>(coeff.contents());
  auto *merged = static_cast<float *>(streams.contents()); auto *result = static_cast<uint16_t *>(leave.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    const float *z = original.data() + r * W; double square = 0;
    for (uint32_t i = 0; i < W; ++i) square += double(z[i]) * z[i];
    double scale = 1 / std::sqrt(square / W + 1e-6), logits[C];
    for (uint32_t k = 0; k < C; ++k) { double dot = bias[k]; for (uint32_t i = 0; i < W; ++i) dot += z[i] * scale * weight[k * W + i]; logits[k] = dot; }
    double pre[S], post[S], mix[4];
    for (uint32_t i = 0; i < S; ++i) { pre[i] = 1 / (1 + std::exp(-logits[i])); post[i] = 2 / (1 + std::exp(-logits[i + S])); }
    for (uint32_t i = 0; i < 4; ++i) mix[i] = logits[4 + i];
    for (uint32_t it = 0; it < 20; ++it) {
      for (uint32_t i = 0; i < S; ++i) { double a = mix[i*2], v = mix[i*2+1], m = std::max(a,v), n = m + std::log(std::exp(a-m)+std::exp(v-m)); mix[i*2]-=n; mix[i*2+1]-=n; }
      for (uint32_t j = 0; j < S; ++j) { double a = mix[j], v = mix[2+j], m = std::max(a,v), n = m + std::log(std::exp(a-m)+std::exp(v-m)); mix[j]-=n; mix[2+j]-=n; }
    }
    for (auto &v : mix) v = std::exp(v);
    for (uint32_t i = 0; i < S; ++i) check(std::abs(c[r*6+i] - post[i]) < 2e-5);
    for (uint32_t i = 0; i < 4; ++i) check(std::abs(c[r*6+2+i] - mix[i]) < 2e-5);
    for (uint32_t d = 0; d < H; ++d) {
      double expected = pre[0]*z[d] + pre[1]*z[H+d];
      check(std::abs(f32(b[r*H+d]) - expected) <= std::abs(expected)/128 + 2e-5);
      double mean = 0;
      for (uint32_t i = 0; i < S; ++i) { double v = mix[i*2]*z[d] + mix[i*2+1]*z[H+d] + post[i]*f32(y[r*H+d]); check(std::abs(merged[r*W+i*H+d]-v) < 3e-5); mean += v / S; }
      check(std::abs(f32(result[r*H+d]) - mean) <= std::abs(mean)/128 + 2e-5);
    }
  }
  metal::CommandGraph enterGraph; ops::ManifoldHyperConnection::addEnter(enterGraph, input, streams, shape, rows); run(backend, enterGraph);
  for (uint32_t r = 0; r < rows; ++r) for (uint32_t s = 0; s < S; ++s) for (uint32_t d = 0; d < H; ++d)
    check(merged[r*W+s*H+d] == f32(enter[r*H+d]));
}
}
int main(int argc, char **argv) { @autoreleasepool { try { if (argc != 2) return 2; metal::MetalBackend backend(argv[1]); for (uint32_t n : {1u, 3u, 8u, 37u}) test(backend, n); std::cout << "manifold PASS\n"; } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; } } }
