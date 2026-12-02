import hashlib
from pathlib import Path
import tempfile
import unittest

import gguf
import numpy as np

from build import Header, replace
from fetch import LAYERS
from measure import BF16, Q8


class RoundTrip(unittest.TestCase):
    def test_matched_and_resized_slots(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            root = Path(d); base = root/'base.gguf'
            w = gguf.GGUFWriter(base, 'inkling2_loop')
            w.add_string('test.scalar','untouched'); w.add_array('test.array',['a','longer string'])
            names = [f'blk.{i}.attn_output.weight' for i in LAYERS]
            a = np.arange(-16,16,dtype=np.float32); a[0] = -127
            values = np.stack((a,2*a))
            for i,name in enumerate(names):
                w.add_tensor(name, gguf.quantize(values,Q8), raw_dtype=Q8)
                w.add_tensor(f'blk.{18+i}.attn_post_conv.weight', np.array([i,-0.,-2.75],dtype=np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            original = base.read_bytes(); reader = Header(base)
            self.assertEqual(len(reader.tensors),12)
            for dtype in (Q8,BF16):
                patches = {}; expected = {}
                for i,name in enumerate(names):
                    # Preserve the exact scale of each Q8 block; encode distinct rows and layers.
                    v = values.copy(); v[:,1] = [i+5,2*(i+5)]
                    patches[name] = root/f'{i}-{dtype.name}.bin'
                    expected[name] = v; patches[name].write_bytes(gguf.quantize(v,dtype).tobytes())
                dst = root/f'edited-{dtype.name}.gguf'
                replace(base,dst,reader,patches,dtype)
                out = gguf.GGUFReader(dst)
                self.assertEqual(bytes(out.data[:out.tensors[0].field.offset]), original[:reader.tensors[0].field.offset])
                self.assertEqual(out.fields['test.array'].contents(), ['a','longer string'])
                for before,after in zip(reader.tensors,out.tensors,strict=True):
                    self.assertEqual(before.name,after.name)
                    np.testing.assert_array_equal(after.shape,before.shape)
                    if before.name in patches:
                        self.assertEqual(after.tensor_type,dtype)
                        np.testing.assert_array_equal(gguf.dequantize(after.data,dtype),expected[before.name])
                    else:
                        self.assertEqual(after.tensor_type,before.tensor_type)
                        self.assertEqual(after.data.tobytes(),before.data.tobytes())
                self.assertEqual(base.read_bytes(),original)
                self.assertNotEqual(hashlib.sha256(original).digest(),hashlib.sha256(dst.read_bytes()).digest())


if __name__ == '__main__':
    unittest.main()
