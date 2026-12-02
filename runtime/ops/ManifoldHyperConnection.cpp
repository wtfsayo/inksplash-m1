#include "ops/ManifoldHyperConnection.hpp"
#include "metal/abi/ManifoldHyperConnection.h"
#include "ops/BufferExtent.hpp"
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {
void requireShape(ManifoldHyperShape s, uint32_t rows) {
  // The route reads a row's streams and the router as float4s.
  if (!rows || !s.hidden || s.hidden % 4 || !s.streams || s.streams > MANIFOLD_HYPER_MAX_STREAMS || !s.iterations)
    throw std::invalid_argument("invalid manifold hyper-connection shape");
}
ManifoldHyperParams params(ManifoldHyperShape s, uint32_t rows) { return {rows, s.hidden, s.streams, s.iterations}; }
uint64_t streamBytes(ManifoldHyperShape s, uint32_t rows) { return uint64_t{rows} * s.width() * sizeof(float); }
uint64_t rowBytes(ManifoldHyperShape s, uint32_t rows) { return uint64_t{rows} * s.hidden * sizeof(uint16_t); }
metal::DispatchSize grid(ManifoldHyperShape s, uint32_t rows) {
  return {rows, (s.hidden + MANIFOLD_HYPER_THREADS - 1) / MANIFOLD_HYPER_THREADS, 1};
}
constexpr metal::DispatchSize threads{MANIFOLD_HYPER_THREADS, 1, 1};
}
uint64_t ManifoldHyperConnection::coefficientBytes(ManifoldHyperShape s, uint32_t rows) noexcept {
  return uint64_t{rows} * (s.streams + s.streams * s.streams) * sizeof(float);
}
void ManifoldHyperConnection::addEnter(metal::CommandGraph &g, metal::MetalBuffer input, metal::MetalBuffer streams,
                                       ManifoldHyperShape s, uint32_t rows) {
  requireShape(s, rows);
  requireBytes(input, rowBytes(s, rows), "manifold input");
  requireBytes(streams, streamBytes(s, rows), "manifold streams");
  g.add("manifold_hyper_enter", {std::move(input), std::move(streams)}, params(s, rows), grid(s, rows), threads);
}
void ManifoldHyperConnection::addRoute(metal::CommandGraph &g, metal::MetalBuffer streams,
                                       const ManifoldHyperRouter &router, metal::MetalBuffer branch,
                                       metal::MetalBuffer coefficients, ManifoldHyperShape s, uint32_t rows) {
  requireShape(s, rows);
  requireBytes(streams, streamBytes(s, rows), "manifold streams");
  requireBytes(router.weight, uint64_t{s.coefficients()} * s.width() * sizeof(float), "manifold router weight");
  requireBytes(router.bias, uint64_t{s.coefficients()} * sizeof(float), "manifold router bias");
  requireBytes(branch, rowBytes(s, rows), "manifold branch");
  requireBytes(coefficients, coefficientBytes(s, rows), "manifold coefficients");
  g.add("manifold_hyper_route_s" + std::to_string(s.streams),
        {std::move(streams), router.weight, router.bias, std::move(branch), std::move(coefficients)},
        params(s, rows), {rows, 1, 1}, threads);
}
void ManifoldHyperConnection::addMerge(metal::CommandGraph &g, metal::MetalBuffer streams, metal::MetalBuffer output,
                                       metal::MetalBuffer coefficients, ManifoldHyperShape s, uint32_t rows) {
  requireShape(s, rows);
  requireBytes(streams, streamBytes(s, rows), "manifold streams");
  requireBytes(output, rowBytes(s, rows), "manifold output");
  requireBytes(coefficients, coefficientBytes(s, rows), "manifold coefficients");
  g.add("manifold_hyper_merge", {std::move(streams), std::move(output), std::move(coefficients)}, params(s, rows),
        grid(s, rows), threads);
}
void ManifoldHyperConnection::addLeave(metal::CommandGraph &g, metal::MetalBuffer streams, metal::MetalBuffer output,
                                       ManifoldHyperShape s, uint32_t rows) {
  requireShape(s, rows);
  requireBytes(streams, streamBytes(s, rows), "manifold streams");
  requireBytes(output, rowBytes(s, rows), "manifold output");
  g.add("manifold_hyper_leave", {std::move(streams), std::move(output)}, params(s, rows), grid(s, rows), threads);
}
}
