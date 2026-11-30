import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const source=await readFile(new URL('./head-reader.js',import.meta.url),'utf8');
const {TurboHeadReader}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
for(const bits of [8,4]) {
    const rows=4096, width=1536, stride=width*bits/8;
    const packed=new Uint8Array(stride);
    for(let i=0;i<width;i++) {
        const q=i%((1<<bits)-1)-((1<<(bits-1))-1);
        if(bits===8) packed[i]=q&255;
        else packed[i>>1]|=(q&15)<<((i&1)*4);
    }
    const scales=new Uint8Array(96);
    for(let g=0;g<48;g++) new DataView(scales.buffer).setUint16(g*2,0x3f00,true);
    const files=new Map(),chunks=[];
    for(let start=0;start<262144;start+=rows) {
        const c={start,rows,packed:`p${start}`,scales:`s${start}`,packed_bytes:rows*stride,scales_bytes:rows*96};
        chunks.push(c);
        files.set(c.packed,{size:c.packed_bytes,slice:(a,b)=>{assert.equal(b-a,stride);return new Blob([packed]);}});
        files.set(c.scales,{size:c.scales_bytes,slice:(a,b)=>{assert.equal(b-a,96);return new Blob([scales]);}});
    }
    const m={format:'gemma4-turbo-head-v1',shape:[262144,width],group_size:32,scale_dtype:'BF16_LE',modes:{[bits]:{chunks}}};
    const reader=new TurboHeadReader(m,files,bits);
    const out=await reader.embeddingRows([0,4095,4096,262143]);
    for(let i=0;i<out.length;i++) assert.equal(out[i],((i%width)%((1<<bits)-1)-((1<<(bits-1))-1))*0.5);
    console.log(`PASS INT${bits} embedding row decoding, signed values, chunk boundaries`);
}
// Execute actual cache class with a lightweight byte-copy mock.
const model=await readFile(new URL('./gemma4-webgpu.js',import.meta.url),'utf8');
const code=model.slice(model.indexOf('const PREFILL_BLOCK'),model.indexOf('export class Gemma4WebGPU'));
const U={STORAGE:1,COPY_DST:2,COPY_SRC:4};
const createBuffer=(_d,size)=>({size,data:new Float32Array(size/4),destroy(){}});
const KVCache=new Function('U','createBuffer',code+'\nreturn KVCache;')(U,createBuffer);
const encoder={copyBufferToBuffer(src,off,dst,to,bytes){dst.data.set(src.data.slice(off/4,(off+bytes)/4),to/4);}};
for(const sliding of [true,false]) {
    const c=new KVCache({},1,4096,'test',sliding);
    let pos=0;
    for(const rows of [128,128,128,127,1,1,128,1,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128]) {
        if(pos+rows>4096) break;
        const k={data:Float32Array.from({length:rows},(_,i)=>pos+i+1)};
        c.append(encoder,k,k,rows,pos,[]);
        for(let qp=pos;qp<pos+rows;qp++) {
            const first=sliding?Math.max(0,qp-511):0;
            for(let key=first;key<=qp;key++) assert.equal(c.k.data[key%c.capacity],key+1);
        }
        pos+=rows;
    }
    console.log(`PASS ${sliding?'local ring':'global growth'} through ${pos} tokens, capacity ${c.capacity}`);
}
// Mathematical check of the tile recurrence (not a GPU execution test).
for(const n of [1,63,64,65,512,639,4096]) {
    const scores=Array.from({length:n},(_,i)=>70*Math.sin(i*0.23)+0.03*i);
    const values=Array.from({length:n},(_,i)=>Math.cos(i*0.13));
    const max=Math.max(...scores);
    const weights=scores.map(s=>Math.exp(s-max));
    const ref=weights.reduce((a,w,i)=>a+w*values[i],0)/weights.reduce((a,w)=>a+w,0);
    let m=-3.4e38, sum=0, acc=0;
    for(let base=0;base<n;base+=64) {
        const end=Math.min(n,base+64), next=Math.max(m,...scores.slice(base,end));
        const correction=Math.exp(m-next);
        sum*=correction; acc*=correction;
        for(let j=base;j<end;j++) { const w=Math.exp(scores[j]-next);sum+=w;acc+=w*values[j]; }
        m=next;
    }
    assert.ok(Math.abs(ref-acc/sum)<1e-12);
}
console.log('PASS online-softmax recurrence (CPU double precision)');
