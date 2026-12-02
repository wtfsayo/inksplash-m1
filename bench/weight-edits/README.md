# Weight editing on Apple silicon

These are offline experiments. Neither changes the input checkpoint, and neither is required to serve a LoRA. A smaller quantization error is not a coding benchmark result.

## Inkling: replace six attention output matrices

From `inkling/`, on macOS and an APFS volume, point `BASE` at Unsloth's `Inkling-2-Mini-UD-Q4_K_M.gguf` (revision `8078d149286eec7193795413b9e0643da6d11fa1`). The builder checks the file digest before editing. Use new directories on the same volume as `BASE` for the output. Keep at least 10 GiB free in addition to space for the modified file extents.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python gguf==0.19.0 numpy==2.4.6 requests==2.34.2
.venv/bin/python -m unittest test_builder
.venv/bin/python fetch.py sources
.venv/bin/python build.py "$BASE" sources variants
```

`fetch.py` downloads only the six BF16 matrices from each pinned source, Thinking Machines' stock model and `autotrust/inkling-2-mini-concise`. `build.py` writes a **matched stock control** and an edited GGUF. Both pass through the same quantizer. Comparing only against the original GGUF would confound the edit with quantization. `variants/manifest.sqlite` records tensor digests, formats and the error from encoding each change. The builder also writes a BF16 pair when the Q8 error exceeds the size of an edit. Pass either output to the usual [Inkling assembler](../inkling/README.md).

## SenseNova: allocate precision across repeated layers

From `sensenova/`, set `ROOT` to a directory containing the model's `bf16`, `mlx6`, `mlx8` and `dflash2` downloads. The three target configurations must match the source revision recorded in `capture.py`. The teacher runs the Python model implementation from `mlx8`; review that checkpoint's `sensenova_loop.py` before capture.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python mlx==0.32.4 mlx-lm==0.32.2 numpy==2.5.5
.venv/bin/python -m unittest test_calibrate
.venv/bin/python capture.py --teacher "$ROOT/mlx8" --device gpu --out samples.sqlite
.venv/bin/python calibrate.py --root "$ROOT" --samples samples.sqlite --device gpu --restore 8 --out candidate
```

Capture samples all 56 layer visits using the included prompts. Calibration folds channel scales into each feed-forward block's up and down projections before quantization. `--restore 8` gives eight physical layers a 6-bit down projection instead of 4-bit; repeated visits share one set of weights. `candidate/calibration.sqlite` records fit and held-out errors, and `candidate/assembly` is the model directory. No weights, generated replies or private sessions are distributed here.

For the coding calibration, run `python3 code_corpus.py coding.json` and add `--corpus coding.json` to `capture.py`. This generates 16 examples from your Python standard library, not benchmark answers. The capture records the digest of the exact corpus used.
