// A sidecar through the native loader and both Metal dispatches, without a model download.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/GgufFile.hpp"
#include "model/Inkling.hpp"
#include "ops/Lora.hpp"

#import <Foundation/Foundation.h>

#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace splash;
using namespace splash::test;
namespace gg = splash::test::gguf;
constexpr uint32_t from = 67, to = 19, rank = 35, rows = 5;

model::InklingWeights base() {
  model::InklingWeights weights;
  weights.layers.resize(model::InklingLayout::storedLayers);
  weights.layout.hiddenSize = from;
  weights.layout.attentionWidth = to;
  weights.layout.attentionKvHeads = 1;
  weights.layout.attentionHeadDimension = 13;
  return weights;
}

const std::vector<gg::Key> metadata{
    gg::stringKey("general.architecture", "inkling2_loop"), gg::stringKey("general.type", "adapter"),
    gg::stringKey("adapter.type", "lora"), gg::float32Key("adapter.lora.alpha", rank * 0.5f)};

template <typename T> gg::Bytes bytes(const std::vector<T> &v) {
  gg::Bytes data(v.size() * sizeof(T));
  std::memcpy(data.data(), v.data(), data.size());
  return data;
}

void projections(metal::MetalBackend &backend, const std::filesystem::path &path) {
  std::vector<float> a(rank * from);
  std::vector<_Float16> b(to * rank);
  std::vector<uint16_t> x(rows * from);
  for (size_t i = 0; i < a.size(); ++i) a[i] = (int(i % 17) - 8) / 16.0f + 0.00001f;
  for (size_t i = 0; i < b.size(); ++i) b[i] = (int(i % 11) - 5) / 16.0f;
  for (size_t i = 0; i < x.size(); ++i) x[i] = floatToBf16((int(i % 13) - 6) / 8.0f);
  auto input = sharedBuffer(backend, x.size() * sizeof(uint16_t));
  std::memcpy(input.contents(), x.data(), input.sizeBytes());
  auto low = sharedBuffer(backend, rows * rank * sizeof(float));
  std::string nonzeroDigest;
  for (bool zero : {false, true}) {
    if (zero) std::fill(b.begin(), b.end(), 0);
    const auto file = gg::file(metadata, {{"blk.1.attn_q.weight.lora_a", {from, rank}, model::ggml::kF32, bytes(a)},
                                         {"blk.1.attn_q.weight.lora_b", {rank, to}, model::ggml::kF16, bytes(b)}});
    writeFile(path, file);
    auto weights = base();
    require(model::inklingLoraBytes(weights.layout, path) == (from + to) * rank * sizeof(_Float16),
            "preflight did not count the converted F16 matrices");
    const auto digest = model::loadInklingLora(backend, weights, path);
    require(digest == model::weightDigest(file), "digest is not the sidecar SHA-256");
    if (zero) require(digest != nonzeroDigest, "changed weights did not change the fingerprint");
    else nonzeroDigest = digest;
    const auto &w = weights.layers[1];
    require(w.loraQ && !w.loraK && !w.loraV && !w.loraO && !weights.layers[0].loraQ, "wrong adapter slots");
    const auto &lora = *w.loraQ;
    require(lora.scale == 0.5f && lora.rank == rank, "wrong alpha/rank");
    for (size_t i = 0; i < a.size(); ++i)
      require(static_cast<const _Float16 *>(lora.a.contents())[i] == static_cast<_Float16>(a[i]), "F32 to F16");
    require(!std::memcmp(lora.b.contents(), b.data(), b.size() * sizeof(_Float16)), "F16 matrix changed");
    // Separate projection, Q at the start of a packed row, and K/V in its interior.
    for (const auto [stride, column] : {std::pair{to, 0u}, std::pair{43u, 0u}, std::pair{43u, 21u}}) {
      std::vector<uint16_t> y(rows * stride);
      for (size_t i = 0; i < y.size(); ++i) y[i] = i % 7 ? floatToBf16((int(i % 19) - 9) / 8.0f) : 0x8000;
      auto out = sharedBuffer(backend, y.size() * sizeof(uint16_t));
      std::memcpy(out.contents(), y.data(), out.sizeBytes());
      metal::CommandGraph graph;
      ops::addLora(graph, input, lora.a, lora.b, low, out, rows, {from, to, stride, column, rank, lora.scale});
      (void)backend.submitCommandAsync(graph.dispatches()).wait();
      const auto *got = static_cast<const uint16_t *>(out.contents());
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < stride; ++j) {
          const auto at = r * stride + j;
          if (zero || j < column || j >= column + to) {
            require(got[at] == y[at], "zero B or a neighboring packed column changed base bits");
            continue;
          }
          double expected = bf16ToFloat(y[at]);
          for (uint32_t k = 0; k < rank; ++k) {
            double dot = 0;
            for (uint32_t i = 0; i < from; ++i)
              dot += bf16ToFloat(x[r * from + i]) * double(static_cast<_Float16>(a[k * from + i]));
            expected += dot * double(b[(j - column) * rank + k]) * 0.5;
          }
          require(std::abs(bf16ToFloat(got[at]) - expected) <= 0.5 * ulpBf16(float(expected)) + 1e-6,
                  "LoRA projection differs from fp64 reference");
        }
      }
    }
  }
}

void loader(metal::MetalBackend &backend, const std::filesystem::path &path) {
  using namespace model;
  std::vector<gg::Tensor> tensors;
  const auto pair = [&](std::string name, uint32_t in, uint32_t out) {
    const auto prefix = "blk.0." + name + ".weight.lora_";
    tensors.push_back({prefix + "a", {in, 2}, ggml::kF16, gg::Bytes(4 * in)});
    tensors.push_back({prefix + "b", {2, out}, ggml::kF16, gg::Bytes(4 * out)});
  };
  pair("attn_k", from, 13);
  pair("attn_v", from, 13);
  pair("attn_output", to, from);
  const auto load = [&](const auto &keys, const auto &ts) {
    writeFile(path, gg::file(keys, ts));
    auto w = base();
    (void)loadInklingLora(backend, w, path);
    return w;
  };
  auto keys = metadata;
  keys[0] = gg::stringKey("general.architecture", "inkling2");
  const auto valid = load(keys, tensors);
  const auto &layer = valid.layers[0];
  require(!layer.loraQ && layer.loraK && layer.loraV && layer.loraO, "partial K/V/O sidecar loaded incorrectly");
  const auto reject = [&](std::string_view reason) {
    rejects([&] { (void)load(keys, tensors); }, reason, "accepted invalid sidecar");
  };
  keys[0] = gg::stringKey("general.architecture", "llama");
  reject("metadata");
  keys = metadata;
  keys.push_back(gg::stringArrayKey("adapter.modifiers", {"dora"}));
  reject("array metadata");
  keys.pop_back();
  keys.push_back(gg::stringKey("adapter.variant", "dora"));
  reject("metadata");
  keys.pop_back();
  for (float alpha : {0.0f, -1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    keys.back() = gg::float32Key("adapter.lora.alpha", alpha);
    reject("alpha");
  }
  keys = metadata;
  tensors.back().dims = {from, 2};
  reject("shape or type");
  tensors.back().dims = {2, from};
  tensors.back().type = ggml::kBF16;
  reject("shape or type");
  tensors.back().type = ggml::kF16;
  tensors.push_back({"blk.24.attn_q.weight.lora_a", {1}, ggml::kF16, gg::Bytes(2)});
  reject("tensor name");
  tensors.pop_back();
  tensors.pop_back();
  reject("incomplete");
  tensors.clear();
  reject("tensor name");
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 2) throw std::invalid_argument("usage: inkling-lora METALLIB");
      metal::MetalBackend backend(argv[1]);
      TemporaryDirectory temp("splash-inkling-lora");
      const auto path = temp.path() / "lora.gguf";
      require(!model::findInklingLora(temp.path()), "base assembly unexpectedly has an adapter");
      std::filesystem::create_symlink("weights.gguf", path);
      rejects([&] { (void)model::findInklingLora(temp.path()); }, "not a regular file",
              "broken sidecar silently selected the base model");
      loader(backend, path);
      projections(backend, path);
      require(model::findInklingLora(temp.path()) == path, "assembly symlink was not selected");
      std::cout << "inkling_lora_test: PASS (GGUF loader, packed and separate projections, zero B)\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "inkling_lora_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
