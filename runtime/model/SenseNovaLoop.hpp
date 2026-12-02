#pragma once

#include "model/QwenHybridLayout.hpp"
#include "model/QwenTarget.hpp"
#include "model/QwenTargetFiles.hpp"
#include "ops/ManifoldHyperConnection.hpp"
#include "metal/abi/RoPE.h"

#include <cstdint>
#include <string_view>

namespace splash::model {

struct SenseNovaLoopSchedule final {
  uint32_t weightLayers = 32;
  uint32_t first = 4;
  uint32_t end = 28;
  uint32_t passes = 2;
  bool operator==(const SenseNovaLoopSchedule &) const = default;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return first < end && end <= weightLayers && passes > 0 &&
           uint64_t{weightLayers} + uint64_t{passes - 1} * (end - first) <= 64;
  }
  [[nodiscard]] constexpr uint32_t visits() const noexcept {
    return weightLayers + (passes - 1) * (end - first);
  }
  [[nodiscard]] constexpr uint32_t weightLayer(uint32_t visit) const noexcept {
    if (visit < first) return visit;
    const uint32_t loopVisit = visit - first, length = end - first;
    if (loopVisit < passes * length) return first + loopVisit % length;
    return visit - (passes - 1) * length;
  }
  [[nodiscard]] constexpr bool manifold(uint32_t visit) const noexcept {
    const uint32_t layer = weightLayer(visit);
    return layer >= first && layer < end;
  }
  [[nodiscard]] constexpr bool attention(uint32_t visit) const noexcept {
    return (weightLayer(visit) + 1) % 4 == 0;
  }
  [[nodiscard]] constexpr uint32_t slot(uint32_t visit) const noexcept {
    uint32_t result = 0;
    for (uint32_t i = 0; i < visit; ++i) result += attention(i) == attention(visit);
    return result;
  }
};

struct SenseNovaLoopLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "qwen3_5_text";
  static constexpr std::string_view ggufArchitecture = "sensenova_loop";
  static constexpr bool loadsSafetensors = true;
  SenseNovaLoopSchedule schedule{};
  uint32_t manifoldIterations = 20;

  constexpr SenseNovaLoopLayout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 524'288,
                          .configContextTokens = 524'288,
                          .layers = 56,
                          .physicalLayers = 32,
                          .hiddenSize = 4096,
                          .vocabularySize = 248320,
                          .packedGdnWidth = 12544,
                          .packedFullWidth = 10240,
                          .convolutionDimension = 8192,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 32,
                          .gdnHeadDimension = 128,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 16,
                          .attentionKvHeads = 4,
                          .attentionHeadDimension = 256,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.501731F,
                          .rotaryPairs = 32,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248044,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 12288,
                          .manifoldFirstLayer = 4,
                          .manifoldEndLayer = 28,
                          .manifoldStreams = 2},
                         "SenseNova-Loop-9B"} {}
  bool operator==(const SenseNovaLoopLayout &) const = default;
};

struct SenseNovaLoopLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
  ops::ManifoldHyperRouter attentionRouter;
  ops::ManifoldHyperRouter ffnRouter;
};

[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const SenseNovaLoopLayerWeights &) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const SenseNovaLoopLayerWeights &) noexcept;
using SenseNovaLoopWeights = QwenTargetWeights<SenseNovaLoopLayout, SenseNovaLoopLayerWeights>;
[[nodiscard]] SenseNovaLoopWeights loadSenseNovaLoopWeights(metal::MetalBackend &, SenseNovaLoopLayout,
                                                          const QwenTargetFiles &);
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const SenseNovaLoopWeights &, const QwenTargetGeometry &,
                                                         metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const SenseNovaLoopLayout &, const QwenTargetGeometry &,
                                                            uint32_t, uint64_t);

} // namespace splash::model
