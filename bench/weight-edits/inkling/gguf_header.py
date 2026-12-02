import struct

import gguf
import numpy as np


class Header(gguf.GGUFReader):
    """Index tensors without creating several ndarray objects per vocabulary token."""

    def _get_field_parts(self, offset, raw_type):
        array = gguf.GGUFValueType.ARRAY
        if raw_type != array:
            return super()._get_field_parts(offset, raw_type)
        if self.byte_order == 'S':
            raise ValueError('Expected native little-endian GGUF')
        item_type, count = struct.unpack_from('<IQ', self.data, offset)
        cursor = offset + 12
        if item_type == gguf.GGUFValueType.STRING:
            for _ in range(count):
                length, = struct.unpack_from('<Q', self.data, cursor)
                cursor += 8 + length
        else:
            cursor += count * np.dtype(self.gguf_scalar_to_np[item_type]).itemsize
        if cursor > self.data.size:
            raise ValueError('Truncated metadata array')
        return cursor-offset, [self.data[offset:cursor]], [], [array, gguf.GGUFValueType(item_type)]
