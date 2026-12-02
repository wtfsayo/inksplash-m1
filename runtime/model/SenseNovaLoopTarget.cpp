#include "model/SenseNovaLoop.hpp"

#include "ops/AneFfn.hpp"
#include "ops/Normalization.hpp"

#include <stdexcept>
#include <utility>

namespace splash::model {
namespace {

constexpr uint32_t kDecodeRows = ExecutionLimits::maximumBatchWidth * ExecutionLimits::targetVerifyRows;

struct ManifoldScratch final {
  metal::MetalBuffer streams;
  metal::MetalBuffer branch;
  metal::MetalBuffer coefficients;
};

uint64_t scratchBytes(const QwenTargetGeometry &geometry, uint32_t rows) {
  const uint64_t streams = uint64_t{rows} * geometry.hiddenSize * geometry.manifoldStreams * sizeof(float);
  const uint64_t branch = uint64_t{rows} * geometry.hiddenSize * sizeof(uint16_t);
  const ops::ManifoldHyperShape shape{geometry.hiddenSize, geometry.manifoldStreams, 20};
  return alignUp(streams) + alignUp(branch) + alignUp(ops::ManifoldHyperConnection::coefficientBytes(shape, rows));
}

class SenseNovaLoopTarget final : public QwenTarget {
public:
  SenseNovaLoopTarget(const SenseNovaLoopWeights &weights, const QwenTargetGeometry &geometry,
                      metal::MetalBackend &backend, const ops::ExecutionPlans &operators, uint32_t chunks)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights), chunks_(chunks) {
    if (!chunks || !weights.layout.schedule.valid() || weights.layers.size() != geometry.weightLayers() ||
        weights.layout.schedule.visits() != geometry.layers)
      throw std::invalid_argument("invalid SenseNova loop geometry");
    const uint64_t before = backend.memoryStats().allocatedBytes;
    prefillStride_ = scratchBytes(geometry, ExecutionLimits::prefillTokenBudget);
    prefill_ = backend.allocateBuffer(prefillStride_ * chunks, metal::BufferStorage::Shared, "manifold-prefill");
    allocated_.prefill = metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
    const uint64_t decodeBefore = backend.memoryStats().allocatedBytes;
    decode_ = backend.allocateBuffer(scratchBytes(geometry, kDecodeRows),
                                     metal::BufferStorage::Shared, "manifold-decode");
    allocated_.decode = metal::allocationDelta(decodeBefore, backend.memoryStats().allocatedBytes);
  }

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override { return allocated_; }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *) override {
    if (chunks.size() > chunks_) throw std::invalid_argument("too many SenseNova prefill chunks");
    std::vector<Step> steps = prefillSteps<Step>(graph, chunks, kv, spilled, layers, nullptr);
    for (size_t i = 0; i < steps.size(); ++i) {
      steps[i].scratch = scratch(chunks[i].decode ? decode_ : prefill_, chunks[i].decode ? 0 : i * prefillStride_,
                                 chunks[i].decode ? kDecodeRows : ExecutionLimits::prefillTokenBudget);
    }
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override {
    addNormalizedHead(graph, weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), rows, scratch);
  }

private:
  friend class QwenTarget;
  struct Step : PrefillStep { ManifoldScratch scratch{}; };
  const SenseNovaLoopWeights &weights_;
  uint32_t chunks_;
  uint64_t prefillStride_ = 0;
  metal::MetalBuffer prefill_, decode_;
  QwenTargetScratchBytes allocated_{};

  [[nodiscard]] ManifoldScratch scratch(const metal::MetalBuffer &base, uint64_t offset, uint32_t rows) const {
    const ops::ManifoldHyperShape shape{geometry_.hiddenSize, geometry_.manifoldStreams, weights_.layout.manifoldIterations};
    const uint64_t streams = uint64_t{rows} * shape.width() * sizeof(float);
    const uint64_t branch = uint64_t{rows} * shape.hidden * sizeof(uint16_t);
    const uint64_t coefficients = ops::ManifoldHyperConnection::coefficientBytes(shape, rows);
    ManifoldScratch result{backend_.view(base, offset, streams),
                           backend_.view(base, offset + alignUp(streams), branch),
                           backend_.view(base, offset + alignUp(streams) + alignUp(branch), coefficients)};
    return result;
  }

  void addPrefillBegin(Step &) const {}
  [[nodiscard]] bool attends(uint32_t visit) const { return weights_.layout.schedule.attention(visit); }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }

  void addPrefillLayer(Step &step, uint32_t visit) const {
    const auto &schedule = weights_.layout.schedule;
    const uint32_t physical = schedule.weightLayer(visit);
    const SenseNovaLoopLayerWeights &layer = weights_.layers[physical];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const metal::MetalBuffer input = b.hidden[visit & 1], output = b.hidden[(visit & 1) ^ 1];
    if (!schedule.manifold(visit)) {
      planOutputRows(step, visit);
      const metal::MetalBuffer residual = std::visit([&](const auto &mixer) {
        const auto normalized = ops::Normalization::addRms(step.graph, input, layer.inputNorm, b.normalized,
            geometry_.hiddenSize, step.rows, b.linearScratch, operators_.linear().plan(mixer.inputProjection, step.rows).input(), true);
        const BlockOutput block{std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>
                                    ? b.gdnOutput : b.attentionOutput, input};
        addPrefillMixer(step, mixer, normalized, block);
        return block.rows;
      }, layer.mixer);
      addPrefillDenseFfn(step, visit, layer.postAttentionNorm, *denseFfn(layer), residual,
                         step.readRows.empty() ? output : input);
      return;
    }
    const ops::ManifoldHyperShape shape{geometry_.hiddenSize, geometry_.manifoldStreams, weights_.layout.manifoldIterations};
    const auto fuseMerge = [&](const ops::Projection &p) {
      const auto plan = operators_.linear().plan(p, step.rows);
      return step.decode && plan.configuration().tile == ops::LinearTile::GgufRegister &&
             plan.configuration().fp32Table && !p.rotation && p.blocks().segments.size() == 1 &&
             !p.blocks().segments.front().isFloat() && p.blocks().segments.front().columnOffset == 0 &&
             p.blocks().segments.front().outputSize == p.outputSize;
    };
    if (physical == geometry_.manifoldFirstLayer)
      ops::ManifoldHyperConnection::addEnter(step.graph, input, step.scratch.streams, shape, step.rows);
    ops::ManifoldHyperConnection::addRoute(step.graph, step.scratch.streams, layer.attentionRouter,
                                          step.scratch.branch, step.scratch.coefficients, shape, step.rows);
    std::visit([&](const auto &mixer) {
      const auto normalized = ops::Normalization::addRms(step.graph, step.scratch.branch, layer.inputNorm, b.normalized,
          geometry_.hiddenSize, step.rows, b.linearScratch, operators_.linear().plan(mixer.inputProjection, step.rows).input(), true);
      const bool fused = fuseMerge(mixer.outputProjection);
      const BlockOutput block{std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>
                                  ? b.gdnOutput : b.attentionOutput, {},
                              fused ? step.scratch.streams : metal::MetalBuffer{},
                              fused ? step.scratch.coefficients : metal::MetalBuffer{},
                              fused ? shape.streams : 0};
      addPrefillMixer(step, mixer, normalized, block);
      if (!fused)
        ops::ManifoldHyperConnection::addMerge(step.graph, step.scratch.streams, block.rows,
                                              step.scratch.coefficients, shape, step.rows);
    }, layer.mixer);
    ops::ManifoldHyperConnection::addRoute(step.graph, step.scratch.streams, layer.ffnRouter,
                                          step.scratch.branch, step.scratch.coefficients, shape, step.rows);
    const ops::Linear &projection = operators_.linear();
    const auto ffn = *denseFfn(layer);
    auto normalized = ops::Normalization::addRms(step.graph, step.scratch.branch, layer.postAttentionNorm, b.normalized,
        geometry_.hiddenSize, step.rows, b.linearScratch, projection.swiGluInput(ffn, step.rows, step.rows), true);
    if (step.rows <= ops::kMaximumDecodeTileRows) {
      projection.add(step.graph, {.input = b.normalized, .output = b.denseIntermediate, .gateScratch = b.denseGateScratch,
                                  .scratch = b.linearScratch, .prepared = normalized},
                     *ffn.up, projection.plan(*ffn.up, step.rows, ops::LinearEpilogue::GateUp, ffn.gate, step.rows), ffn.gate);
    } else {
      normalized = projection.add(step.graph, {.input = b.normalized, .output = b.denseGateScratch,
                                               .scratch = b.linearScratch, .prepared = normalized},
                                   *ffn.gate, projection.plan(*ffn.gate, step.rows, ops::LinearEpilogue::None, nullptr, step.rows));
      projection.add(step.graph, {.input = b.normalized, .output = b.denseIntermediate, .gateScratch = b.denseGateScratch,
                                  .scratch = b.linearScratch, .prepared = normalized},
                     *ffn.up, projection.plan(*ffn.up, step.rows, ops::LinearEpilogue::UpWithGate, nullptr, step.rows));
    }
    const bool fused = fuseMerge(*ffn.down);
    projection.add(step.graph, {.input = b.denseIntermediate, .output = step.scratch.branch, .scratch = b.linearScratch,
                                .manifoldStreams = fused ? step.scratch.streams : metal::MetalBuffer{},
                                .manifoldCoefficients = fused ? step.scratch.coefficients : metal::MetalBuffer{},
                                .manifoldStreamCount = fused ? shape.streams : 0},
                   *ffn.down, projection.plan(*ffn.down, step.rows, ops::LinearEpilogue::None, nullptr, step.rows));
    if (!fused)
      ops::ManifoldHyperConnection::addMerge(step.graph, step.scratch.streams, step.scratch.branch,
                                            step.scratch.coefficients, shape, step.rows);
    if (physical + 1 == geometry_.manifoldEndLayer || geometry_.captureSlot(visit))
      ops::ManifoldHyperConnection::addLeave(step.graph, step.scratch.streams, output, shape, step.rows);
  }

  void addPrefillExperts(Step &step, uint32_t visit) const {
    const auto &b = step.buffers;
    addReadRows(step, b.hidden[visit & 1], b.hidden[(visit & 1) ^ 1]);
    addDraftCapture(step, visit, b.hidden[(visit & 1) ^ 1]);
  }

  [[nodiscard]] metal::MetalBuffer addPrefillEnd(Step &step) const {
    const auto hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const auto *d = step.decode) {
      addNormalizedHead(step.graph, weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                        step.buffers.linearScratch);
      addDraftCapture(step, geometry_.layers, d->finalHidden);
    } else if (geometry_.captureSlot(geometry_.layers)) {
      ops::Normalization::addRms(step.graph, hidden, weights_.finalNorm, step.buffers.normalized,
                                 geometry_.hiddenSize, step.rows);
      addDraftCapture(step, geometry_.layers, step.buffers.normalized);
    }
    return hidden;
  }
};

} // namespace

std::unique_ptr<QwenTarget> makeQwenTarget(const SenseNovaLoopWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<SenseNovaLoopTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const SenseNovaLoopLayout &, const QwenTargetGeometry &geometry,
                                              uint32_t chunks, uint64_t) {
  return {scratchBytes(geometry, ExecutionLimits::prefillTokenBudget) * chunks,
          scratchBytes(geometry, kDecodeRows)};
}

} // namespace splash::model
