import hashlib
import math

import gguf
import numpy as np

from fetch import LAYERS, SHAPE

Q8 = gguf.GGMLQuantizationType.Q8_0
BF16 = gguf.GGMLQuantizationType.BF16
ARMS = ('stock', 'concise')
STOCK_SHA = (
    'ff991920db195e0b713f3054709824ae19ab66618b4cc272800c8f928f7723f6',
    '6c15a1b3feb28a93388822f916140d28f05769edc535a476553e058c3fde1934',
    '0461a4bc12a2f628969acbd49f74d06972b422f0aa7648fc41fcd8c5eef796f4',
    '639d761035018b0b8945ee90c5ba9cc3b2c78a59e7cf8523d3bd496d8d7c4555',
    '45157bbb79f4dc1dba0cb4e407b7601f7efcb4d0fa4d7a241f1de5b54c8afa17',
    '3f4e5de3083c8602205cd63e7dea7e8d18ea38bf02db42fb90ad230357da2ad6',
)


def measure(sources, work, db):
    db.execute('''create table signal(layer integer primary key, n integer, changed_bf16 integer,
        changed_q8_decoded integer, q8_bytes integer, changed_q8_bytes integer,
        stock_l2 real, delta_l2 real, q8_delta_l2 real, delta_error_l2 real, delta_dot_q8_delta real,
        stock_q8_error_l2 real, concise_q8_error_l2 real)''')
    db.execute('''create view fidelity as select layer, delta_l2/stock_l2 as relative_source_delta,
        q8_delta_l2/delta_l2 as norm_ratio, delta_dot_q8_delta/(delta_l2*q8_delta_l2) as cosine,
        delta_dot_q8_delta/(delta_l2*delta_l2) as projected_gain, delta_error_l2/delta_l2 as relative_delta_error,
        stock_q8_error_l2/stock_l2 as relative_stock_q8_error from signal''')
    for layer in LAYERS:
        raw = []
        for arm in ARMS:
            path = sources / f'{arm}-{layer}.bf16'
            expected, = db.execute('select tensor_sha256 from sources where arm=? and layer=?', (arm,layer)).fetchone()
            if arm == 'stock' and expected != STOCK_SHA[layer-LAYERS.start]:
                raise ValueError(f'Wrong stock slice pin: {path}')
            with path.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                    raise ValueError(f'BF16 source hash mismatch: {path}')
            raw.append(np.memmap(path, mode='r', dtype=np.uint8, shape=(SHAPE[0], 2*SHAPE[1])))
        sums = np.zeros(7, dtype=np.float64)
        counts = np.zeros(4, dtype=np.int64)
        with (work / f'stock-{layer}.q8').open('xb') as s, (work / f'concise-{layer}.q8').open('xb') as c:
            for i in range(0, SHAPE[0], 32):
                a,b = [gguf.dequantize(x[i:i+32], BF16) for x in raw]
                aq,bq = [gguf.quantize(x, Q8) for x in (a,b)]
                s.write(memoryview(aq)); c.write(memoryview(bq))
                ad,bd = [gguf.dequantize(x, Q8) for x in (aq,bq)]
                d, dq = b-a, bd-ad
                squares = (a, d, dq, dq-d, ad-a, bd-b)
                sums[:6] += [np.einsum('ij,ij->', x, x, dtype=np.float64) for x in squares]
                sums[6] += np.einsum('ij,ij->', d, dq, dtype=np.float64)
                counts += [np.count_nonzero(d), np.count_nonzero(dq), aq.nbytes, np.count_nonzero(aq!=bq)]
        norm,delta,qdelta,err,stock_err,concise_err = map(math.sqrt,sums[:6])
        db.execute('insert into signal values(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                   (layer, math.prod(SHAPE), *map(int,counts), norm,delta,qdelta,err,sums[6],stock_err,concise_err))
