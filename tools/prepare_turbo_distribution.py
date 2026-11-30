#!/usr/bin/env python3
"""Bounded-memory conversion of existing text-only CORE; no requantization of QAT tensors."""
import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path
import numpy as np

NAME = 'model.language_model.embed_tokens.weight'
GROUP = 32


def header(path):
    with path.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        if n > 100_000_000:
            raise ValueError('Invalid header size')
        h = json.loads(f.read(n))
    return 8 + n, h


def f32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def require_finite(x, name):
    if not np.isfinite(x).all():
        raise FloatingPointError(f'{name}: nonfinite values')
    return x


def probe_logits(x, probes):
    # Independent non-BLAS contraction, float64 accumulation.
    require_finite(x, 'probe weights')
    require_finite(probes, 'probe vectors')
    return require_finite(np.einsum('ij,kj->ik', x, probes,
        dtype=np.float64, optimize=False), 'probe logits')


def quantize(x, bits):
    g = x.reshape(len(x), -1, GROUP)
    qmax = (1 << (bits - 1)) - 1
    s = np.max(np.abs(g), axis=-1) / qmax
    s = np.where(s == 0, 1, s).astype(np.float32)
    u = s.view(np.uint32)
    sb = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype('<u2')
    s = f32(sb)
    if not np.all(np.isfinite(s)) or np.any(s == 0):
        raise ValueError('Invalid scale')
    ratio = require_finite(g / s[..., None], "quantization ratio")
    q = np.clip(np.rint(ratio), -qmax, qmax).astype(np.int8)
    restored = (q.astype(np.float32) * s[..., None]).reshape(x.shape)
    require_finite(restored, "restored weights")
    q = q.reshape(x.shape)
    if bits == 4:
        n = q.astype(np.uint8) & 15
        packed = n[:, ::2] | (n[:, 1::2] << 4)
    else:
        packed = q.view(np.uint8)
    return packed, sb, restored


def copy_core(src, dst, base, h):
    out = {'__metadata__': h.get('__metadata__', {})}
    offset = 0
    names = sorted((n for n in h if n not in ('__metadata__', NAME)), key=lambda n: h[n]['data_offsets'][0])
    for n in names:
        a, b = h[n]['data_offsets']
        out[n] = {**h[n], 'data_offsets': [offset, offset + b - a]}
        offset += b - a
    raw = json.dumps(out, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 8)
    hashes = {}
    with src.open('rb') as r, dst.open('wb') as w:
        w.write(struct.pack('<Q', len(raw)))
        w.write(raw)
        for n in names:
            a, b = h[n]['data_offsets']
            r.seek(base + a)
            digest = hashlib.sha256()
            left = b - a
            while left:
                chunk = r.read(min(left, 4 << 20))
                if not chunk:
                    raise EOFError(n)
                w.write(chunk)
                digest.update(chunk)
                left -= len(chunk)
            hashes[n] = digest.hexdigest()
    ob, oh = header(dst)
    with dst.open('rb') as r:
        for n in names:
            a, b = oh[n]['data_offsets']
            r.seek(ob + a)
            digest = hashlib.sha256()
            left = b - a
            while left:
                chunk = r.read(min(left, 4 << 20))
                if not chunk:
                    raise EOFError(n)
                digest.update(chunk)
                left -= len(chunk)
            if digest.hexdigest() != hashes[n]:
                raise ValueError('CORE mismatch: ' + n)
    return hashes


def convert(src, out, modes, chunk_rows=4096, batch=256):
    base, h = header(src)
    info = h[NAME]
    vocab, width = info['shape']
    a, b = info['data_offsets']
    if info['dtype'] != 'BF16' or width % GROUP or b-a != vocab*width*2:
        raise ValueError('Unexpected embedding format')
    if any('embed_tokens_per_layer.weight' in n for n in h):
        raise ValueError('Use extracted CORE, not original checkpoint')
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    hashes = copy_core(src, out/'core-no-head.safetensors', base, h)
    mm = np.memmap(src, mode='r', dtype='<u2', offset=base+a, shape=(vocab,width))
    rng = np.random.default_rng(42)
    probes = rng.normal(size=(8,width)).astype(np.float32) / np.sqrt(width)
    stats = {bits: {'sse':0., 'max_abs':0., 'logit_sse':0., 'logit_max_abs':0., 'best':np.full(8,-np.inf), 'ids':np.zeros(8,dtype=int), 'chunks':[]} for bits in modes}
    best = np.full(8,-np.inf)
    ids = np.zeros(8,dtype=int)
    for start in range(0,vocab,chunk_rows):
        end = min(start+chunk_rows,vocab)
        files = {}
        for bits in modes:
            folder = out/f'head-int{bits}'
            folder.mkdir(exist_ok=True)
            p = folder/f'{start:06d}.packed.bin'
            s = folder/f'{start:06d}.scales.bin'
            files[bits] = (p.open('wb'), s.open('wb'))
            stats[bits]['chunks'].append({'start':start,'rows':end-start,'packed':str(p.relative_to(out)),'scales':str(s.relative_to(out))})
        try:
            for i in range(start,end,batch):
                x = f32(np.asarray(mm[i:min(i+batch,end)]))
                if not np.isfinite(x).all():
                    raise ValueError('Nonfinite source')
                ref = probe_logits(x, probes)
                j = ref.argmax(axis=0)
                v = ref[j,np.arange(8)]
                mask = v > best
                best[mask], ids[mask] = v[mask], i+j[mask]
                for bits in modes:
                    p,s,y = quantize(x,bits)
                    files[bits][0].write(p.tobytes())
                    files[bits][1].write(s.tobytes())
                    st = stats[bits]
                    d = y-x
                    z = probe_logits(y, probes)
                    ld = require_finite(z - ref, "logit difference")
                    st['sse'] += float(np.sum(d*d,dtype=np.float64))
                    st['max_abs'] = max(st['max_abs'],float(np.max(np.abs(d))))
                    st['logit_sse'] += float(np.sum(ld*ld,dtype=np.float64))
                    st['logit_max_abs'] = max(st['logit_max_abs'],float(np.max(np.abs(ld))))
                    j = z.argmax(axis=0)
                    v = z[j,np.arange(8)]
                    mask = v > st['best']
                    st['best'][mask], st['ids'][mask] = v[mask], i+j[mask]
        finally:
            for pair in files.values():
                for f in pair: f.close()
        print(f'{end}/{vocab}',flush=True)
    manifest = {'format':'gemma4-turbo-head-v1','shape':[vocab,width],'group_size':GROUP,'scale_dtype':'BF16_LE','encoding':'signed twos complement, low nibble first','core':'core-no-head.safetensors','core_tensor_sha256':hashes,'ple':'reuse existing ple-w4 unchanged','modes':{}}
    for bits,st in stats.items():
        for c in st['chunks']:
            for key, size in [('packed',c['rows']*width*bits//8),('scales',c['rows']*width//GROUP*2)]:
                p = out/c[key]
                if p.stat().st_size != size: raise ValueError(str(p))
                c[key+'_bytes'] = size
        manifest['modes'][str(bits)] = {'chunks':st['chunks'],'weight_rmse':(st['sse']/(vocab*width))**.5,'weight_max_abs':st['max_abs'],'synthetic_logit_rmse':(st['logit_sse']/(vocab*8))**.5,'synthetic_logit_max_abs':st['logit_max_abs'],'synthetic_argmax_matches':int(np.sum(st['ids']==ids)),'synthetic_probe_count':8,'synthetic_argmax_ids':st['ids'].tolist()}
    manifest['bf16_synthetic_argmax_ids'] = ids.tolist()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='chunks'} for k,v in manifest['modes'].items()},indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('core',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--bits',nargs='+',type=int,choices=[4,8],default=[8,4])
    args = p.parse_args()
    convert(args.core,args.output,list(dict.fromkeys(args.bits)))
