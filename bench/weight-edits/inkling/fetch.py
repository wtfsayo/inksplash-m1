"""Fetch only six BF16 matrices per source. Output is a new directory."""
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys

import requests

STOCK = ('thinkingmachines/Inkling-2-Mini', 'c9d028302cd0f035fdf8e7e91f089a4ce94d2195',
         'model-00001-of-00001.safetensors', '65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1', 19526019168)
CONCISE = ('autotrust/inkling-2-mini-concise', 'f35309b95b56bc9e49fb88c836880872c6e56f15',
           'model-wsp-edit.safetensors', '582354e49b6a75055cd9708c60c378e0ea01c43f550ef1047cef597e598bc9a0', 84935368)
LAYERS = range(18, 24)
SHAPE = (2304, 3072)


def fetch(out):
    out.mkdir()
    with sqlite3.connect(out / 'sources.sqlite') as db, requests.Session() as session:
        db.execute('create table sources(arm text, layer integer, repo text, revision text, shard text, shard_sha256 text, key text, start_byte integer, length integer, tensor_sha256 text, primary key(arm,layer))')
        for arm, (repo, rev, shard, digest, size) in [('stock', STOCK), ('concise', CONCISE)]:
            url = f'https://huggingface.co/{repo}/resolve/{rev}/{shard}'

            def get(start, stop):
                with session.get(url, params={'bytes': f'{start}-{stop-1}'}, headers={'Range': f'bytes={start}-{stop-1}', 'Accept-Encoding': 'identity'}, stream=True, timeout=(15, 120)) as r:
                    r.raise_for_status()
                    if not any(h.headers.get('X-Repo-Commit') == rev and h.headers.get('X-Linked-Etag', '').strip('"') == digest for h in r.history):
                        raise ValueError(f'Wrong Hub source: {repo}/{shard}')
                    if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{stop-1}/{size}':
                        raise ValueError(f'Range not honored: {repo}/{shard} [{start}:{stop}]')
                    chunk = r.raw.read(stop-start+1)
                    if len(chunk) != stop-start:
                        raise ValueError('Wrong range length')
                    return chunk

            prefix = get(0, 8)
            header_len, = struct.unpack('<Q', prefix)
            if not 0 < header_len < 1 << 23:
                raise ValueError('Invalid header length')
            header = get(8, 8 + header_len)
            entries = json.loads(header)
            # The concise shard consists entirely of these six ranges: authenticate it end to end.
            full = hashlib.sha256(prefix + header)
            cursor = 8 + header_len
            for layer in LAYERS:
                key = f'model.llm.layers.{layer}.attn.wo_ud.weight'
                t = entries[key]
                start, stop = (v + 8 + header_len for v in t['data_offsets'])
                if not (t['dtype'] == 'BF16' and tuple(t['shape']) == SHAPE and 0 <= start < stop <= size and stop-start == 2*SHAPE[0]*SHAPE[1]):
                    raise ValueError(f'Unexpected tensor {key}: {t}')
                raw = get(start, stop)
                if arm == 'concise':
                    if start != cursor:
                        raise ValueError('Unexpected concise shard order')
                    full.update(raw)
                    cursor = stop
                (out / f'{arm}-{layer}.bf16').write_bytes(raw)
                db.execute('insert into sources values(?,?,?,?,?,?,?,?,?,?)', (arm,layer,repo,rev,shard,digest,key,start,len(raw),hashlib.sha256(raw).hexdigest()))
            if arm == 'concise' and (cursor != size or full.hexdigest() != digest):
                raise ValueError('Concise shard SHA256 mismatch')
    print('Fetched 12 pinned BF16 ranges; verified complete concise shard SHA256.')


if __name__ == '__main__':
    fetch(Path(sys.argv[1]))
