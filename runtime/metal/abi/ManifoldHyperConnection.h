#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define MANIFOLD_HYPER_THREADS 256u
#define MANIFOLD_HYPER_MAX_STREAMS 4u

struct ManifoldHyperParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t iterations;
};
static_assert(sizeof(ManifoldHyperParams) == 16, "manifold parameters must match Metal");
