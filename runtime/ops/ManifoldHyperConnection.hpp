#pragma once

// Manifold-constrained hyper-connections (kernels/shared/manifold_hyper_connection.metal): SenseNova-Loop's residual
// of `streams` parallel fp32 streams per row inside its mHC layers. Each block (a layer's mixer, then its FFN) reads
// one row routed from the streams and writes its output back through a learned stream mix:
//   flat   = the row's streams, [streams * hidden] fp32
//   z      = flat * rsqrt(mean(flat^2) + 1e-6)                       (no weight)
//   logits = z . W^T + b                                              (W fp32 [2S + S*S][S * hidden], b fp32)
//   pre    = sigmoid(logits[0, S))       post = 2 sigmoid(logits[S, 2S))
//   mix    = Sinkhorn(logits[2S, 2S + S*S) as S x S, `iterations` log-space rounds: rows, then columns), exp
//   branch = sum_s pre[s] stream[s]                  (the block's input, before its norm)
//   stream'[i] = sum_j mix[i][j] stream[j] + post[i] * output    (merge, after the block)
// model/SenseNovaLoopTarget.cpp composes them around each mHC layer's mixer and FFN; the streams start as copies of
// the row entering the first mHC layer (addEnter) and leave as their mean after the last (addLeave), on every pass.

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

struct ManifoldHyperShape final {
  uint32_t hidden = 0;
  uint32_t streams = 0;
  uint32_t iterations = 0;
  // The router's outputs a row: pre, post and the S x S mix.
  [[nodiscard]] constexpr uint32_t coefficients() const noexcept { return 2 * streams + streams * streams; }
  [[nodiscard]] constexpr uint32_t width() const noexcept { return streams * hidden; }
};

// A router's weights: W fp32 [coefficients][width], b fp32 [coefficients].
struct ManifoldHyperRouter final {
  metal::MetalBuffer weight;
  metal::MetalBuffer bias;
};

struct ManifoldHyperConnection final {
  // Bytes of a row's routing coefficients (post then mix, fp32), which addRoute writes and addMerge reads.
  [[nodiscard]] static uint64_t coefficientBytes(ManifoldHyperShape shape, uint32_t rows) noexcept;
  // streams[r][s] = row r of `input` (bf16 [rows][hidden]) for every stream s: the first mHC layer's entry.
  static void addEnter(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer streams,
                       ManifoldHyperShape shape, uint32_t rows);
  // The router of `rows` rows of `streams` (fp32 [rows][streams][hidden]): their branch, bf16 [rows][hidden], and
  // their post and mix coefficients into `coefficients` (coefficientBytes).
  static void addRoute(metal::CommandGraph &graph, metal::MetalBuffer streams, const ManifoldHyperRouter &router,
                       metal::MetalBuffer branch, metal::MetalBuffer coefficients, ManifoldHyperShape shape,
                       uint32_t rows);
  // streams = mix . streams + post (x) output, in place; `output` the block's output, bf16 [rows][hidden].
  static void addMerge(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer output,
                       metal::MetalBuffer coefficients, ManifoldHyperShape shape, uint32_t rows);
  // The mean of each row's streams, bf16 [rows][hidden] into `output`: the last mHC layer's exit.
  static void addLeave(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer output,
                       ManifoldHyperShape shape, uint32_t rows);
};

} // namespace splash::ops
