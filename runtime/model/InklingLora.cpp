#include "model/Inkling.hpp"

#include "model/GgufFile.hpp"
#include "model/WeightStore.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace splash::model {
namespace {

double loraAlpha(const GgufFile &file) {
  const auto &metadata = file.metadata();
  const auto architecture = metadata.architecture();
  if ((architecture != InklingLayout::ggufArchitecture && architecture != "inkling2") ||
      metadata.stringValue("general.type") != "adapter" || metadata.stringValue("adapter.type") != "lora")
    throw GgufError("unsupported Inkling LoRA metadata");
  const auto alpha = metadata.floatValue("adapter.lora.alpha");
  if (!alpha || !std::isfinite(*alpha) || *alpha <= 0) throw GgufError("invalid Inkling LoRA alpha");
  // Reject modifiers we cannot apply, including metadata arrays the general GGUF reader skips.
  for (const auto &[key, _] : metadata.strings)
    if (key != "general.architecture" && key != "general.type" && key != "adapter.type" && key != "general.name")
      throw GgufError("unsupported Inkling LoRA metadata: " + key);
  for (const auto &[key, _] : metadata.unsigneds)
    if (key != "general.alignment" && key != "general.quantization_version")
      throw GgufError("unsupported Inkling LoRA metadata: " + key);
  for (const auto &[key, _] : metadata.floats)
    if (key != "adapter.lora.alpha") throw GgufError("unsupported Inkling LoRA metadata: " + key);
  if (file.hasArrayMetadata()) throw GgufError("unsupported Inkling LoRA array metadata");
  return *alpha;
}

metal::MetalBuffer upload(metal::MetalBackend &backend, const WeightSource &source, const GgufTensor &t) {
  const size_t count = t.elements();
  auto buffer = backend.allocateBuffer(count * sizeof(_Float16), metal::BufferStorage::Shared, t.name);
  if (t.type == ggml::kF16) {
    source.readData(t.offset, {static_cast<uint8_t *>(buffer.contents()), count * sizeof(_Float16)});
  } else {
    // Convert directly into the final buffer without holding a second matrix.
    std::array<float, 16384> values;
    auto *dest = static_cast<_Float16 *>(buffer.contents());
    for (size_t at = 0; at < count; at += values.size()) {
      const size_t n = std::min(values.size(), count - at);
      source.readData(t.offset + at * sizeof(float), {reinterpret_cast<uint8_t *>(values.data()), n * sizeof(float)});
      std::copy_n(values.begin(), n, dest + at);
    }
  }
  return buffer;
}

std::string fileDigest(const WeightSource &source) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  std::array<uint8_t, 65536> bytes;
  for (uint64_t offset = 0; offset < source.bytes(); offset += bytes.size()) {
    const size_t count = std::min<uint64_t>(bytes.size(), source.bytes() - offset);
    source.readFile(offset, std::span(bytes).first(count));
    CC_SHA256_Update(&context, bytes.data(), static_cast<CC_LONG>(count));
  }
  std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest;
  CC_SHA256_Final(digest.data(), &context);
  return digestHex(digest);
}

using LoraSlot = std::optional<InklingLora> InklingLayerWeights::*;
struct Pair {
  uint32_t layer;
  LoraSlot slot;
  const GgufTensor *a, *b;
  uint32_t rank;
  float scale;
};

std::vector<Pair> plan(const GgufFile &file, const InklingLayout &layout) {
  const double alpha = loraAlpha(file);
  const uint32_t hidden = layout.hiddenSize, q = layout.attentionWidth;
  const uint32_t kv = layout.attentionKvHeads * layout.attentionHeadDimension;
  struct Projection {
    std::string_view name;
    uint32_t input, output;
    LoraSlot slot;
  };
  const Projection projections[] = {{"attn_q", hidden, q, &InklingLayerWeights::loraQ},
                                    {"attn_k", hidden, kv, &InklingLayerWeights::loraK},
                                    {"attn_v", hidden, kv, &InklingLayerWeights::loraV},
                                    {"attn_output", q, hidden, &InklingLayerWeights::loraO}};
  std::vector<Pair> pairs;
  for (uint32_t layer = 0; layer < InklingLayout::storedLayers; ++layer) {
    for (const auto &p : projections) {
      const auto prefix = "blk." + std::to_string(layer) + "." + std::string(p.name) + ".weight.lora_";
      const GgufTensor *a = file.find(prefix + "a"), *b = file.find(prefix + "b");
      if (!a && !b) continue;
      if (!a || !b) throw GgufError("incomplete Inkling LoRA pair: " + prefix);
      const auto matrix = [](const GgufTensor &t) {
        return t.dims.size() == 2 && (t.type == ggml::kF16 || t.type == ggml::kF32);
      };
      if (!matrix(*a) || !matrix(*b) || a->dims[0] != p.input || a->dims[1] > hidden ||
          b->dims[0] != a->dims[1] || b->dims[1] != p.output)
        throw GgufError("unsupported Inkling LoRA tensor shape or type: " + prefix);
      const auto rank = static_cast<uint32_t>(a->dims[1]); // GGUF dimensions are nonzero.
      const float scale = static_cast<float>(alpha / rank);
      if (!std::isfinite(scale) || scale == 0) throw GgufError("invalid Inkling LoRA scale");
      pairs.push_back({layer, p.slot, a, b, rank, scale});
    }
  }
  if (pairs.empty() || pairs.size() * 2 != file.tensors().size()) throw GgufError("unsupported Inkling LoRA tensor name");
  return pairs;
}

} // namespace

std::optional<std::filesystem::path> findInklingLora(const std::filesystem::path &root) {
  auto path = root / "lora.gguf";
  if (!std::filesystem::exists(std::filesystem::symlink_status(path))) return std::nullopt;
  if (!std::filesystem::is_regular_file(path)) throw GgufError("lora.gguf is not a regular file");
  return path;
}

uint64_t inklingLoraBytes(const InklingLayout &layout, const std::filesystem::path &path) {
  WeightSource source(path);
  const GgufFile file(source);
  uint64_t bytes = 0;
  for (const Pair &p : plan(file, layout)) bytes += (p.a->elements() + p.b->elements()) * sizeof(_Float16);
  return bytes;
}

std::string loadInklingLora(metal::MetalBackend &backend, InklingWeights &weights, const std::filesystem::path &path) {
  WeightSource source(path);
  const GgufFile file(source);
  const auto baseline = backend.memoryStats().allocatedBytes;
  for (const Pair &p : plan(file, weights.layout))
    weights.layers.at(p.layer).*p.slot = InklingLora{upload(backend, source, *p.a), upload(backend, source, *p.b),
                                                     p.rank, p.scale};
  const auto digest = fileDigest(source);
  source.checkUnchanged();
  weights.actualAllocatedBytes += metal::allocationDelta(baseline, backend.memoryStats().allocatedBytes);
  return digest;
}

} // namespace splash::model
