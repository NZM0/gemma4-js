import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
globalThis.GPUBufferUsage = {STORAGE:1,COPY_SRC:2,COPY_DST:4};
const source = await readFile(new URL('./gpu-runtime.js',import.meta.url),'utf8');
const {ScratchPool,decodeArgmax} = await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
let created=0, destroyed=0;
const device={createBuffer({size}){created++;return {size,destroy(){assert.equal(this.dead,undefined);this.dead=true;destroyed++;}};}};
const pool=new ScratchPool(device,64);
const a=pool.acquire(32), b=pool.acquire(32);
assert.notEqual(a,b);
assert.equal(pool.release(a),true);
assert.equal(pool.release(a),false);
const c=pool.acquire(32);
assert.equal(a,c);
assert.equal(pool.release(b),true);
assert.equal(pool.release(c),true);
assert.equal(pool.summary().retainedBytes,64);
const d=pool.acquire(128);
pool.release(d);
assert.equal(d.dead,true);
pool.trim();
assert.equal(pool.summary().retainedBytes,0);
pool.acquire(16);
pool.dispose();
assert.equal(created,destroyed);
assert.equal(pool.summary().live,0);
assert.equal(pool.summary().reused,1);
console.log('PASS actual ScratchPool ownership, exact size reuse, cap, trim, disposal');
assert.deepEqual(decodeArgmax([3,-1,262143,0],262144),{nextTokenId:262143,value:3,min:-1});
for(const record of [[0,0,0,0],[3,-1,0,1],[Infinity,0,0,0],[3,-1,262144,0],[3,-1,0.5,0],[3,4,0,0]]) assert.throws(()=>decodeArgmax(record,262144));
console.log('PASS actual GPU record decoder: finite, distinct logits, valid index');
// CPU implementation of the shader tile indexing, independent scalar dot oracle.
for(const [m,n,k] of [[8,16,64],[13,19,96],[17,33,128]]) {
    const x=Float32Array.from({length:m*k},(_,i)=>Math.sin(i*.17));
    const w=Uint32Array.from({length:n*k/8},(_,i)=>(Math.imul(i+1,2654435761))>>>0);
    const s=Float32Array.from({length:n*k/32},(_,i)=>(i%7+1)/128);
    const at=(o,j)=>(((w[o*k/8+(j>>3)]>>>((j%8)*4))&15)-8)*s[o*k/32+(j>>5)];
    const ref=new Float64Array(m*n),out=new Float64Array(m*n);
    for(let r=0;r<m;r++)for(let o=0;o<n;o++)for(let j=0;j<k;j++)ref[r*n+o]+=x[r*k+j]*at(o,j);
    for(let br=0;br<m;br+=8)for(let bo=0;bo<n;bo+=16) {
        const acc=new Float64Array(128);
        for(let base=0;base<k;base+=64) {
            const xt=new Float64Array(512),wt=new Float64Array(1024);
            for(let lane=0;lane<128;lane++) {
                for(let i=lane;i<512;i+=128) {const r=br+(i>>6),j=base+i%64;if(r<m&&j<k)xt[i]=x[r*k+j];}
                const o=bo+(lane>>3),wi=base/8+lane%8;
                if(o<n&&wi<k/8)for(let j=0;j<8;j++)wt[lane*8+j]=at(o,wi*8+j);
            }
            for(let lane=0;lane<128;lane++)for(let j=0;j<64;j++)acc[lane]+=xt[(lane>>4)*64+j]*wt[(lane%16)*64+j];
        }
        for(let lane=0;lane<128;lane++){const r=br+(lane>>4),o=bo+lane%16;if(r<m&&o<n)out[r*n+o]=acc[lane];}
    }
    for(let i=0;i<ref.length;i++)assert.ok(Math.abs(ref[i]-out[i])<1e-12);
}
console.log('PASS tiled W4 CPU indexing vs scalar reference, partial row/column/K tiles');
