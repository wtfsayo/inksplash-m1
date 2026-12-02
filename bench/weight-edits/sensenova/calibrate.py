#!/usr/bin/env python3
"""Fit native group-64 affine FFNs from BF16; leave the original model directories untouched."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from capture import PLAN, REVISION, source_config

LAYERS = 'language_model.model.layers.'
PROJS = ('gate_proj', 'up_proj', 'down_proj')
ALPHAS = (0.0, 0.5, 1.0)


def spec(bits):
    return {'group_size': 64, 'bits': bits, 'mode': 'affine'}


def channel_scale(moment, alpha):
    s = mx.maximum(moment, 1e-6) ** alpha
    return mx.clip(s / mx.exp(mx.mean(mx.log(s))), 1 / 8, 8)


def fold(up, down, scale):
    # SwiGLU is linear in up's output, not in gate's. No activation or router change at inference.
    return ((up / scale[:, None]).astype(up.dtype), (down * scale).astype(down.dtype))


def qlinear(x, packed, bits):
    return mx.quantized_matmul(x, *packed, transpose=True, **spec(bits))


def metrics(gate, up, down, x, fit, visits):
    # x is [visit, sampled token, hidden]; index the split along the token axis.
    z = nn.silu(x @ gate.T) * (x @ up.T)
    reference = (z @ down.T).astype(mx.float32)
    moment = mx.abs(z[:, fit].astype(mx.float32)).mean(axis=(0, 1))
    g = nn.silu(qlinear(x, mx.quantize(gate, **spec(4)), 4))
    mx.eval(reference, moment, g)
    power = mx.sum(reference * reference, axis=-1)
    splits = [('fit', fit), ('check', np.setdiff1d(np.arange(x.shape[1]), fit).tolist())]
    powers = {k: power[:, sel].sum(axis=1).tolist() for k, sel in splits if sel}
    scores = []
    for alpha in ALPHAS:
        scaled_up, scaled_down = fold(up, down, channel_scale(moment, alpha))
        h = g * qlinear(x, mx.quantize(scaled_up, **spec(4)), 4)
        mx.eval(h)
        for bits in (4, 6):
            diff = qlinear(h, mx.quantize(scaled_down, **spec(bits)), bits).astype(mx.float32) - reference
            sse = mx.sum(diff * diff, axis=-1)
            for k, sel in splits:
                if not sel:
                    continue
                errors = sse[:, sel].sum(axis=1).tolist()
                for i, visit in enumerate(visits):
                    energy = powers[k][i]
                    if not (math.isfinite(errors[i]) and math.isfinite(energy) and energy > 0):
                        raise ValueError(f'unscorable {k} sample at visit {visit}')
                    scores.append((bits, alpha, k, visit, len(sel), errors[i], energy))
    return moment, scores


def allocate(layers, budget):
    best = {}
    for layer, scores in layers.items():
        for bits in (4, 6):
            def loss(alpha):
                return sum(err / energy for b, a, split, _, _, err, energy in scores
                           if (b, a, split) == (bits, alpha, 'fit'))
            best[layer, bits] = min((loss(a), a) for a in ALPHAS)
    # Each down matrix has 4096*12288 elements and equal restore cost. A shared layer pays once, votes twice.
    gain = {i: best[i, 4][0] - best[i, 6][0] for i in layers}
    restore = set(sorted((i for i in layers if gain[i] > 0), key=lambda i: (-gain[i], i))[:budget])
    return {i: (b, best[i, b][1], gain[i]) for i in layers for b in [6 if i in restore else 4]}


class Source:
    def __init__(self, root):
        self.root = root
        self.index = json.loads((root / 'model.safetensors.index.json').read_bytes())['weight_map']
        if any(Path(s).name != s for s in self.index.values()):
            raise ValueError(f'invalid shard name in {root}')

    def select(self, names):
        by_shard = {}
        for key in names:
            by_shard.setdefault(self.index[key], []).append(key)
        selected = {}
        for shard, keys in by_shard.items():
            # Path-based mx.load is lazy. Drop the other Load nodes before evaluating this physical layer.
            arrays = mx.load(str(self.root / shard))
            selected.update((key, arrays[key]) for key in keys)
        return selected


def load_rows(capture, layer, prompts):
    visits = [v for v, i in enumerate(PLAN) if i == layer]
    xs = []
    fit = []
    for v in visits:
        rows = capture.execute('SELECT prompt,rows,width,f32le FROM sample WHERE layer=? AND visit=? ORDER BY prompt',
                               (layer, v)).fetchall()
        if [r[0] for r in rows] != prompts:
            raise ValueError(f'incomplete inputs, layer {layer} visit {v}')
        parts = []
        mask = []
        for p, n, width, buf in rows:
            if not 1 <= n <= 16 or width != 4096 or len(buf) != n * width * 4:
                raise ValueError(f'invalid activation block, prompt {p} visit {v}')
            parts.append(np.frombuffer(buf, dtype='<f4').reshape(n, width))
            mask.extend([p % 4 != 3] * n)
        if len(mask) > 128 or (fit and mask != fit):
            raise ValueError(f'inconsistent/oversized visits for layer {layer}')
        fit = mask
        xs.append(np.concatenate(parts))
    return mx.array(np.stack(xs)).astype(mx.bfloat16), np.flatnonzero(fit).tolist(), visits


def original(source, layer):
    names = [f'{LAYERS}{layer}.mlp.{p}.weight' for p in PROJS]
    selected = source.select(names)
    weights = tuple(selected[k] for k in names)
    if (any(w.dtype != mx.bfloat16 for w in weights) or
            tuple(w.shape for w in weights) != ((12288, 4096), (12288, 4096), (4096, 12288))):
        raise ValueError(f'invalid source FFN at physical layer {layer}')
    return weights


def pack_ffn(prefix, weights, moment, bits, alpha):
    gate, up, down = weights
    up, down = fold(up, down, channel_scale(moment, alpha))
    tensors = {}
    for p, weight, b in zip(PROJS, (gate, up, down), (4, 4, bits)):
        for suffix, array in zip(('weight', 'scales', 'biases'), mx.quantize(weight, **spec(b))):
            tensors[f'{prefix}{p}.{suffix}'] = array
    return tensors


def rest(names, six, bf):
    controls, keep = [], []
    for name in names:
        if '.linear_attn.in_proj_a.' in name or '.linear_attn.in_proj_b.' in name:
            if name.endswith('.weight'):
                controls.append(name)
        elif '.mlp.' not in name:
            keep.append(name)
    tensors = six.select(keep)
    tensors.update(bf.select(controls))
    if any(tensors[k].dtype != mx.bfloat16 for k in controls):
        raise ValueError('expected BF16 GDN input controls')
    if any(tensors[k].dtype != mx.float32 for k in keep if '.mhc_attn.' in k or '.mhc_ffn.' in k):
        raise ValueError('expected FP32 mHC routers')
    return tensors


def write_checkpoint(target, source_root, six, bf, moments, choices, config):
    target.mkdir()
    quant = spec(6)
    index = {}
    total = 0

    def shard(number, tensors):
        nonlocal total
        name = f'model-{number:05d}-of-00034.safetensors'
        mx.save_safetensors(str(target / name), tensors, metadata={'format': 'mlx'})
        index.update(dict.fromkeys(tensors, name))
        total += sum(a.nbytes for a in tensors.values())

    for i, (bits, alpha, _) in choices.items():
        prefix = f'{LAYERS}{i}.'
        tensors = rest((k for k in six.index if k.startswith(prefix)), six, bf)
        tensors.update(pack_ffn(prefix + 'mlp.', original(bf, i), moments[i], bits, alpha))
        shard(i + 1, tensors)
        del tensors
        for proj, b in zip(PROJS, (4, 4, bits)):
            if b != 6:
                quant[prefix + 'mlp.' + proj] = spec(b)
    outside = [k for k in six.index if not k.startswith(LAYERS)]
    for n, head in enumerate((False, True), start=33):
        shard(n, rest([k for k in outside if ('lm_head.' in k) == head], six, bf))
    config['quantization'] = config['quantization_config'] = quant
    config['sensenova_mlx']['text_only'] = True
    for name in ('vision_file', 'mtp_file', 'mtp_source', 'mtp_revision'):
        config['sensenova_mlx'].pop(name, None)
    (target / 'config.json').write_text(json.dumps(config, indent=2))
    (target / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {'total_size': total}, 'weight_map': index}, indent=2))
    for name in ('model.fp32norms.safetensors', 'sensenova_loop.py', 'tokenizer.json', 'tokenizer_config.json',
                 'chat_template.jinja', 'generation_config.json', 'LICENSE', 'NOTICE'):
        shutil.copyfile(source_root / name, target / name)
    return total


def build(args, tmp):
    root = args.root.resolve()
    config = source_config(root / 'mlx6')
    if config['quantization'] != spec(6) or source_config(root / 'bf16').get('quantization'):
        raise ValueError('expected uniform 6-bit base and unquantized BF16 source')
    if not (root / 'dflash2/config.json').is_file():
        raise FileNotFoundError(root / 'dflash2/config.json')
    with ExitStack() as stack:
        capture = sqlite3.connect(args.samples.resolve().as_uri() + '?mode=ro', uri=True)
        db = sqlite3.connect(tmp / 'calibration.sqlite')
        stack.callback(capture.close)
        stack.callback(db.close)
        meta = dict(capture.execute('SELECT key,value FROM meta'))
        if (meta['revision'] != REVISION or meta['teacher_config_sha256'] !=
                hashlib.sha256((root / 'mlx8/config.json').read_bytes()).hexdigest()):
            raise ValueError('capture does not match the 8-bit teacher')
        prompts = [p for p, in capture.execute('SELECT id FROM prompt ORDER BY id')]
        if not 2 <= len(prompts) <= 16 or prompts != list(range(len(prompts))):
            raise ValueError('invalid calibration prompt set')
        bf, six = (Source(root / d) for d in ('bf16', 'mlx6'))
        db.executescript('''
            CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE score(layer INTEGER,down_bits INTEGER,alpha REAL,split TEXT,visit INTEGER,rows INTEGER,
                               sse REAL,energy REAL,PRIMARY KEY(layer,down_bits,alpha,split,visit));
            CREATE TABLE selection(layer INTEGER PRIMARY KEY, down_bits INTEGER,alpha REAL,restoration_gain REAL);
        ''')
        with args.samples.open('rb') as file:
            meta.update(samples=str(args.samples.resolve()), root=str(root), restore_budget=str(args.restore),
                        samples_sha256=hashlib.file_digest(file, 'sha256').hexdigest())
        db.executemany('INSERT INTO meta VALUES (?,?)', meta.items())
        layers, moments = {}, {}
        for i in range(32):
            x, fit, visits = load_rows(capture, i, prompts)
            moments[i], layers[i] = metrics(*original(bf, i), x, fit, visits)
            db.executemany('INSERT INTO score VALUES (?,?,?,?,?,?,?,?)', [(i, *s) for s in layers[i]])
            db.commit()
        choices = allocate(layers, args.restore)
        db.executemany('INSERT INTO selection VALUES (?,?,?,?)', [(i, *row) for i, row in choices.items()])
        total = write_checkpoint(tmp / 'target', root / 'mlx6', six, bf, moments, choices, config)
        db.execute('INSERT INTO meta VALUES (?,?)', ('target_tensor_bytes', str(total)))
        db.commit()
    assembly = tmp / 'assembly'
    assembly.mkdir()
    for name, path in [('target', '../target'), ('tokenizer', '../target'), ('config.json', '../target/config.json'),
                       ('draft', root / 'dflash2')]:
        (assembly / name).symlink_to(path)
    (assembly / 'model.json').write_text(json.dumps({'version': 1, 'model': str((args.out / 'target').resolve()),
                                                     'target_format': 'mlx-affine', 'vision_format': 'none'}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'models/sn')
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new experiment directory')
    parser.add_argument('--restore', type=int, default=8, help='budget in 4-to-6-bit physical down projections')
    parser.add_argument('--device', choices=['cpu', 'gpu'], required=True)
    args = parser.parse_args()
    if args.out.exists() or not 0 <= args.restore <= 32:
        parser.error('need a new output directory and restoration budget in [0,32]')
    mx.set_default_device(mx.gpu if args.device == 'gpu' else mx.cpu)
    mx.set_cache_limit(256 << 20)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.calibrate-', dir=args.out.parent) as tmp:
        run = Path(tmp) / 'run'
        run.mkdir()
        build(args, run)
        run.rename(args.out)
    print(args.out / 'assembly')


if __name__ == '__main__':
    main()
