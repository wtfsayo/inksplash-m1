"""Build matched Inkling pairs on APFS. The output directory must not exist."""
import argparse
import ctypes
import fcntl
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import tempfile

import gguf
import numpy as np

from fetch import LAYERS, SHAPE
from gguf_header import Header
from measure import ARMS, BF16, Q8, measure

BASE_SHA = '78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae'
BASE_REV = '8078d149286eec7193795413b9e0643da6d11fa1'
CHUNK = 2**20


def uncached(f):
    fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
    return f


def clone(original, target):
    lib = ctypes.CDLL(None, use_errno=True)
    if lib.clonefile(os.fsencode(original), os.fsencode(target), 0):
        raise OSError(ctypes.get_errno(), f'APFS clone failed: {target}')
    target.chmod(0o600)


def ordered(reader):
    return sorted(reader.tensors, key=lambda t: t.data_offset)


def transfer(source, target, count):
    while count:
        block = source.read(min(CHUNK, count))
        if not block:
            raise EOFError(source.name)
        target.write(block)
        count -= len(block)


def replace(original, target, reader, edits, dtype):
    """Repack in physical order only from the first resized tensor onwards."""
    clone(original, target)
    cursor = int(reader.data_offset)
    alignment = int(reader.alignment)
    with original.open('rb') as src, target.open('r+b') as dst:
        uncached(src); uncached(dst)
        for t in ordered(reader):
            if t.data_offset != cursor:
                dst.seek(int(t.field.offset + sum(x.nbytes for x in t.field.parts[:-1])))
                dst.write(struct.pack('<Q', cursor - reader.data_offset))
            if t.name in edits:
                if t.tensor_type != dtype:
                    dst.seek(int(t.field.offset + sum(x.nbytes for x in t.field.parts[:-2])))
                    dst.write(struct.pack('<I', dtype))
                path = edits[t.name]
                block, size = gguf.GGML_QUANT_SIZES[dtype]
                length = t.n_elements // block * size
                if path.stat().st_size != length:
                    raise ValueError(f'Wrong replacement size: {path}')
                with path.open('rb') as patch:
                    dst.seek(cursor)
                    transfer(patch, dst, length)
            else:
                length = t.n_bytes
                if t.data_offset != cursor:
                    src.seek(t.data_offset); dst.seek(cursor)
                    transfer(src, dst, length)
            pad = -(cursor + length) % alignment
            if pad and (t.data_offset != cursor or length != t.n_bytes):
                dst.seek(cursor + length); dst.write(bytes(pad))
            cursor += length + pad
        dst.truncate(cursor)


def inventory(path, variant, db, expected=None):
    r = Header(path)
    meta = hashlib.sha256(r.data[:r.tensors[0].field.offset]).hexdigest()
    digest = hashlib.sha256()
    with path.open('rb') as f:
        uncached(f)
        def consume(n, tensor_hash=None):
            while n:
                chunk = f.read(min(CHUNK,n))
                if not chunk:
                    raise EOFError(path)
                digest.update(chunk)
                if tensor_hash is not None:
                    tensor_hash.update(chunk)
                n -= len(chunk)
        for t in ordered(r):
            if t.data_offset < f.tell():
                raise ValueError(f'Overlapping tensor: {t.name}')
            consume(t.data_offset - f.tell())
            h = hashlib.sha256(); consume(t.n_bytes, h)
            row = (','.join(map(str,t.shape)), t.tensor_type.name, h.hexdigest())
            if expected is not None and expected[t.name] != row:
                raise ValueError(f'Tensor verification failed: {variant}/{t.name}')
            db.execute('insert into tensors values(?,?,?,?,?,?,?)', (variant,t.name,*row,t.data_offset,t.n_bytes))
        consume(path.stat().st_size-f.tell())
    h = digest.hexdigest()
    db.execute('insert into artifacts values(?,?,?,?,?,?,?)', (variant,path.name,path.stat().st_size,h,meta,len(r.fields)-3,len(r.tensors)))
    return r, h, meta


def build(base, sources, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.ink-build-') as tmp:
        work = Path(tmp); out = work / 'artifacts'; out.mkdir()
        source_db = (sources / 'sources.sqlite').resolve().as_uri() + '?mode=ro'
        with sqlite3.connect(work / 'build.sqlite') as db, sqlite3.connect(source_db, uri=True) as src:
            src.backup(db)
            db.executescript('''create table build(base_path text, repo text, revision text, codec text, numpy text);
                create table artifacts(variant text primary key, filename text, bytes integer, sha256 text, metadata_sha256 text, kvs integer, tensors integer);
                create table tensors(variant text, name text, ggml_dimensions text, dtype text, sha256 text, offset integer, bytes integer, primary key(variant,name));
                create table baseline(layer integer primary key, q8_bytes_changed integer, decoded_l2_difference real);''')
            db.execute('insert into build values(?,?,?,?,?)', (str(base.resolve()), 'unsloth/Inkling-2-Mini-GGUF',BASE_REV,importlib.metadata.version('gguf'),np.__version__))
            base_reader, sha, meta = inventory(base, 'original', db)
            if sha != BASE_SHA:
                raise ValueError(f'Wrong original GGUF: {sha}')
            measure(sources, work, db)
            base_rows = {n:(shape,dt,h) for n,shape,dt,h in db.execute("select name,ggml_dimensions,dtype,sha256 from tensors where variant='original'")}
            names = {f'blk.{i}.attn_output.weight':i for i in LAYERS}
            for t in base_reader.tensors:
                if t.name not in names:
                    continue
                if t.tensor_type != Q8 or tuple(t.shape[::-1]) != SHAPE:
                    raise ValueError(f'Unexpected original slot: {t.name}')
                i = names[t.name]
                q = np.memmap(work / f'stock-{i}.q8', mode='r', dtype=np.uint8, shape=t.data.shape)
                changed = 0; squared = 0.
                for j in range(0, SHAPE[0], 32):
                    a,b = t.data[j:j+32], q[j:j+32]
                    changed += np.count_nonzero(a!=b)
                    d = gguf.dequantize(a,Q8) - gguf.dequantize(b,Q8)
                    squared += np.einsum('ij,ij->',d,d,dtype=np.float64)
                db.execute('insert into baseline values(?,?,?)', (i,int(changed),float(squared**0.5)))
            formats = [('q8',Q8,work)]
            if db.execute('select count(*) from fidelity where relative_delta_error > 1').fetchone()[0]:
                formats.append(('bf16',BF16,sources))
            for fmt,dtype,folder in formats:
                # The BF16 stock clone rewrites the tail following the first enlarged slot.
                first = min(t.data_offset for t in base_reader.tensors if t.name in names)
                needed = (base.stat().st_size-first if dtype == BF16 else 0) + 256*2**20
                if shutil.disk_usage(work).free - needed < 10*2**30:
                    raise OSError('Insufficient disk space to retain a 10 GiB reserve')
                template, reader = base, base_reader
                for arm in ARMS:
                    variant = f'{arm}-{fmt}'
                    path = out / (variant+'.gguf')
                    edits = {name:folder/f'{arm}-{layer}.{fmt}' for name,layer in names.items()}
                    replace(template,path,reader,edits,dtype)
                    expected = dict(base_rows)
                    for name, data in edits.items():
                        with data.open('rb') as f:
                            expected[name] = (base_rows[name][0],dtype.name,hashlib.file_digest(f,'sha256').hexdigest())
                    reader, digest, actual_meta = inventory(path,variant,db,expected)
                    if meta != actual_meta or len(reader.tensors) != len(expected):
                        raise ValueError(f'GGUF header mismatch: {variant}')
                    print(f'{variant}: {len(expected)-len(edits)} untouched tensors verified, {len(edits)} verified replacements, SHA256 {digest}', flush=True)
                    template = path
                db.commit()
                with sqlite3.connect(out / 'manifest.sqlite') as published:
                    db.backup(published)
                if fmt == 'q8':
                    out.rename(destination)
                    out.mkdir()
                else:
                    for arm in ARMS:
                        path = out / f'{arm}-{fmt}.gguf'
                        path.rename(destination / path.name)
                    (out/'manifest.sqlite').replace(destination/'manifest.sqlite')
                print(f'Pair published: {destination.resolve()} {fmt}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path); p.add_argument('sources', type=Path); p.add_argument('out', type=Path)
    a = p.parse_args(); build(a.base,a.sources,a.out)
