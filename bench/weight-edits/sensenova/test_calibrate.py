import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from calibrate import ALPHAS, PROJS, Source, allocate, channel_scale, fold, load_rows, metrics, pack_ffn, qlinear, rest


def fixture():
    rng = np.random.default_rng(948)
    def weight(shape):
        return mx.array(rng.normal(0, 0.12, size=shape).astype('f4'))
    gate, up, down = weight((128, 64)), weight((128, 64)), weight((64, 128))
    gain = mx.array(np.tile([0.125, 8.0], 64).astype('f4'))
    return (gate, up * gain[:, None], down / gain), weight((2, 24, 64))


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.set_default_device(mx.cpu)
        mx.disable_compile()

    def test_equivalent_swiglu_projection(self):
        (g, u, d), x = fixture()
        h = nn.silu(x @ g.T)
        s = channel_scale(mx.abs(h * (x @ u.T)).mean(axis=(0, 1)), 0.5)
        up, down = fold(u, d, s)
        np.testing.assert_allclose(np.array((h * (x @ up.T)) @ down.T), np.array((h * (x @ u.T)) @ d.T),
                                   rtol=1e-4, atol=1e-7)

    def test_native_checkpoint_quant_error(self):
        w, x = fixture()
        g, u, d = w = tuple(a.astype(mx.bfloat16) for a in w)
        x = x.astype(mx.bfloat16)
        moment, scores = metrics(*w, x, list(range(16)), [4, 28])
        b, a, _ = allocate({4: scores}, 0)[4]
        self.assertEqual(b, 4)
        self.assertGreater(a, 0)
        rel = lambda alpha, split: sum(err / energy for bits, al, k, _, _, err, energy in scores
                                       if (bits, al, k) == (4, alpha, split))
        self.assertLess(rel(a, 'check'), 0.6 * rel(0, 'check'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors = pack_ffn('mlp.', w, moment, b, a)
            mx.save_safetensors(str(root / 'model.safetensors'), tensors, metadata={'format': 'mlx'})
            (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': dict.fromkeys(tensors, 'model.safetensors')}))
            loaded = Source(root).select(tensors)
            q = [tuple(loaded[f'mlp.{p}.{s}'] for s in ('weight', 'scales', 'biases')) for p in PROJS]
            held = x[:, 16:]
            native = qlinear(nn.silu(qlinear(held, q[0], 4)) * qlinear(held, q[1], 4), q[2], b)
            target = ((nn.silu(held @ g.T) * (held @ u.T)) @ d.T).astype(mx.float32)
            actual = mx.sum((native.astype(mx.float32) - target) ** 2, axis=(1, 2)) / mx.sum(target**2, axis=(1, 2))
            self.assertAlmostEqual(sum(actual.tolist()), rel(a, 'check'), places=6)

    def test_shared_restore_counts_both_visits(self):
        # Layer 4 wins only on its second pass; held-out scores must not affect the budget.
        scores = {i: [(b, a, split, v, 1, (e if b == 4 else 1) if split == 'fit' else 100, 1)
                      for b in (4, 6) for a in ALPHAS for split in ('fit', 'check') for v, e in observations]
                  for i, observations in [(4, [(4, 1), (28, 4)]), (31, [(55, 3)])]}
        self.assertEqual([v[0] for v in allocate(scores, 1).values()], [6, 4])

    def test_visit_rows_and_split(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE sample(prompt,visit,layer,rows,width,f32le)')
            for v in (4, 28):
                for p in range(4):
                    buf = np.full((2, 4096), v + p, dtype='<f4').tobytes()
                    db.execute('INSERT INTO sample VALUES(?,?,4,2,4096,?)', (p, v, buf))
            x, fit, visits = load_rows(db, 4, list(range(4)))
            self.assertEqual(visits, [4, 28]); self.assertEqual(fit, list(range(6)))
            self.assertEqual(x[:, -1, 0].tolist(), [7, 31])
            db.execute('DELETE FROM sample WHERE prompt=2 AND visit=28')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                load_rows(db, 4, list(range(4)))

    def test_controls_come_from_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp, d) for d in ('six', 'bf')]
            control = 'layers.4.linear_attn.in_proj_b'
            router = 'layers.4.mhc_ffn.weight'
            for root, tensors in zip(paths, [{control + '.weight': mx.zeros((1, 12), mx.uint32),
                    control + '.scales': mx.zeros((1, 1)), control + '.biases': mx.zeros((1, 1)),
                    router: mx.array([3.25])}, {control + '.weight': mx.full((1, 64), 5, dtype=mx.bfloat16)}]):
                root.mkdir()
                mx.save_safetensors(str(root / 'model.safetensors'), tensors)
                (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': dict.fromkeys(tensors, 'model.safetensors')}))
            six, bf = map(Source, paths)
            out = rest(six.index, six, bf)
            self.assertEqual(set(out), {control + '.weight', router})
            self.assertEqual(out[control + '.weight'][0, 0].item(), 5)
            self.assertEqual(out[router].dtype, mx.float32)
            self.assertEqual(out[router].item(), 3.25)


if __name__ == '__main__':
    unittest.main()
