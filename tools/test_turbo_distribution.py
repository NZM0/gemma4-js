import tempfile
from pathlib import Path
import json
import struct
import numpy as np
from prepare_turbo_distribution import convert, NAME, f32, header

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    x = np.random.default_rng(7).normal(size=(19,64)).astype(np.float32)
    x[0] = 0
    raw = (x.view(np.uint32) >> 16).astype('<u2').tobytes()
    other = bytes(range(32))
    h = {NAME:{'dtype':'BF16','shape':[19,64],'data_offsets':[0,len(raw)]},'test.weight':{'dtype':'U8','shape':[32],'data_offsets':[len(raw),len(raw)+32]}}
    j = json.dumps(h).encode()
    j += b' ' * (-len(j)%8)
    src = root/'core.safetensors'
    src.write_bytes(struct.pack('<Q',len(j))+j+raw+other)
    out = root/'out'
    convert(src,out,[8,4],chunk_rows=7,batch=3)
    m = json.loads((out/'manifest.json').read_text())
    base,h = header(out/'core-no-head.safetensors')
    assert NAME not in h
    assert (out/'core-no-head.safetensors').read_bytes()[base:] == other
    ref = f32(np.frombuffer(raw,dtype='<u2')).reshape(19,64)
    for bits in (8,4):
        ys = []
        for c in m['modes'][str(bits)]['chunks']:
            p = np.fromfile(out/c['packed'],dtype=np.uint8).reshape(c['rows'],-1)
            if bits == 4:
                q = np.stack([p&15,p>>4],axis=-1).reshape(c['rows'],64).astype(np.int16)
                q[q>=8] -= 16
            else:
                q = p.view(np.int8)
            s = f32(np.fromfile(out/c['scales'],dtype='<u2')).reshape(c['rows'],2)
            ys.append((q.reshape(c['rows'],2,32)*s[...,None]).reshape(c['rows'],64))
        y = np.concatenate(ys)
        assert np.all(y[0]==0)
        assert np.isclose(np.sqrt(np.mean((y-ref)**2)),m['modes'][str(bits)]['weight_rmse'])
    assert m['modes']['8']['weight_rmse'] < m['modes']['4']['weight_rmse']
    print('PASS: streamed CORE, independent packed decode, zero rows, partial chunks, error metrics')
