#!/usr/bin/env python3
"""Sample post-norm MLP inputs on the trusted NetProjects MLX 8-bit text model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import mlx.core as mx
import numpy as np

PLAN = (*range(4), *range(4, 28), *range(4, 28), *range(28, 32))
CORPUS = Path(__file__).with_name('calibration_prompts.json')
REVISION = '329a65f701ba8c48b73c30d0cbaa6f0449733673'


def source_config(directory):
    config = json.loads((directory / 'config.json').read_bytes())
    if (config['sensenova_mlx']['revision'] != REVISION or config['model_file'] != 'sensenova_loop.py'
            or config['text_config']['num_hidden_layers'] != 32 or config['text_config']['hidden_size'] != 4096
            or config['text_config']['intermediate_size'] != 12288):
        raise ValueError(f'unexpected SenseNova checkpoint: {directory}')
    return config


def capture(args, db):
    from mlx_lm import load

    config = source_config(args.teacher)
    if config['quantization'] != {'group_size': 64, 'bits': 8, 'mode': 'affine'}:
        raise ValueError('capture requires the uniform 8-bit reference')
    data = args.corpus.read_bytes()
    corpus = json.loads(data)
    if not (2 <= args.prompts <= len(corpus) and 2 <= args.rows <= 16 and args.prompts * args.rows <= 128
            and args.rows <= args.tokens <= 256):
        raise ValueError('need 2..16 prompts, 2..16 rows, <=128 rows/visit and rows <= tokens <= 256')
    mx.set_default_device(mx.gpu if args.device == 'gpu' else mx.cpu)
    mx.set_cache_limit(256 << 20)
    model, tokenizer = load(str(args.teacher), trust_remote_code=True)
    record(args, db, model, tokenizer, corpus, hashlib.sha256(data).hexdigest())


def record(args, db, model, tokenizer, corpus, corpus_sha256):
    width = model.args.text_config['hidden_size']
    if tuple(model.model.plan) != PLAN:
        raise ValueError('reference execution plan is not the expected 56 visits')
    db.executescript('''
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE prompt(id INTEGER PRIMARY KEY, user TEXT, assistant TEXT, tokens INTEGER, positions TEXT);
        CREATE TABLE sample(prompt INTEGER, visit INTEGER, layer INTEGER, rows INTEGER, width INTEGER,
                            f32le BLOB NOT NULL, PRIMARY KEY(prompt,visit));
        CREATE INDEX physical ON sample(layer,visit,prompt);
    ''')
    db.executemany('INSERT INTO meta VALUES (?,?)', [('revision', REVISION), ('teacher', str(args.teacher.resolve())),
                   ('teacher_config_sha256', hashlib.sha256((args.teacher / 'config.json').read_bytes()).hexdigest()),
                   ('corpus_sha256', corpus_sha256)])
    visit = 0

    def tapped(layer, mlp):
        def call(x):
            nonlocal visit
            if visit >= len(PLAN) or PLAN[visit] != layer or x.shape != (1, len(ids), width):
                raise ValueError(f'unexpected MLP input at visit {visit}, layer {layer}: {x.shape}')
            rows = np.asarray(x[0, positions].astype(mx.float32)).astype('<f4', copy=False)
            if not np.isfinite(rows).all():
                raise ValueError(f'non-finite activations at visit {visit}')
            db.execute('INSERT INTO sample VALUES (?,?,?,?,?,?)', (p, visit, layer, *rows.shape, rows.tobytes()))
            visit += 1
            return mlp(x)
        return call

    for i, layer in enumerate(model.layers):
        layer.mlp = tapped(i, layer.mlp)
    for p, (user, assistant) in enumerate(corpus[:args.prompts]):
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': user}, {'role': 'assistant', 'content': assistant}],
                                             tokenize=False, add_generation_prompt=False, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)[:args.tokens]
        if len(ids) < args.rows:
            raise ValueError(f'prompt {p} too short for {args.rows} distinct positions')
        # Stratify over the whole teacher-forced transcript. Vary phase by prompt to avoid sampling only boundaries.
        index = ((np.arange(args.rows) + ((p * 7) % 17 + 0.5) / 17) * len(ids) / args.rows).astype(np.int32)
        positions = mx.array(index)
        db.execute('INSERT INTO prompt VALUES (?,?,?,?,?)', (p, user, assistant, len(ids), json.dumps(index.tolist())))
        visit = 0
        mx.eval(model.model(mx.array([ids])))  # vocabulary logits are not needed
        if visit != len(PLAN):
            raise ValueError(f'expected {len(PLAN)} visits, captured {visit}')
        db.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', type=Path, default=Path.home() / 'models/sn/mlx8')
    parser.add_argument('--corpus', type=Path, default=CORPUS, help='JSON pairs of user and assistant messages')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'gpu'], required=True)
    parser.add_argument('--prompts', type=int, default=16)
    parser.add_argument('--rows', type=int, default=4, help='sampled positions per prompt per visit')
    parser.add_argument('--tokens', type=int, default=160)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output already exists')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.capture-', dir=args.out.parent) as tmp:
        path = Path(tmp) / 'capture.sqlite'
        db = sqlite3.connect(path)
        try:
            capture(args, db)
        finally:
            db.close()
        os.link(path, args.out)
    print(args.out)


if __name__ == '__main__':
    main()
