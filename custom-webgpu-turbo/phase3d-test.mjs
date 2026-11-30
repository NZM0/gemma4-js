import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
globalThis.GPUBufferUsage={STORAGE:1,COPY_SRC:2,COPY_DST:4,UNIFORM:8};
const source=await readFile(new URL('./gpu-runtime.js',import.meta.url),'utf8');
const {ImmutableUniformCache,BindCache,GPUOps}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
let writes=0, created=0, destroyed=0, binds=0;
const device={
    createBuffer({size,usage}) { created++; return {size,usage,destroy(){assert(!this.dead);this.dead=true;destroyed++;}}; },
    queue:{writeBuffer(buffer,offset,data,start,length){assert(!buffer.dead);writes++;buffer.data=new Uint8Array(data,start,length).slice();}},
    createShaderModule({code}){return {code};},
    createComputePipeline({compute,label}){return {label,code:compute.module.code,getBindGroupLayout(){return {};}};},
    createBindGroup({entries}){binds++;return {entries};}
};
const cache=new ImmutableUniformCache(device,2), trash=[];
const bytes=(...v)=>new Uint8Array(new Uint32Array(v).buffer);
const a=cache.get(bytes(1,2,3,4),trash), b=cache.get(bytes(5,6,7,8),trash);
assert.equal(cache.get(bytes(1,2,3,4),trash),a);
assert.equal(writes,2);
const c=cache.get(bytes(9,10,11,12),trash);
assert.deepEqual(trash,[c]);
assert.deepEqual(Array.from(new Uint32Array(a.data.buffer)),[1,2,3,4]);
assert.deepEqual(cache.summary(),{entries:2,hits:1,misses:3,transient:1});
c.destroy();cache.dispose();assert.equal(created,destroyed);
console.log('PASS immutable uniform reuse, distinct values, bounded fallback, disposal');
const bc=new BindCache(device,2), pipe={getBindGroupLayout(){return {};}};
const ba=bc.get(pipe,[a,b]);assert.equal(bc.get(pipe,[a,b]),ba);
assert.notEqual(bc.get(pipe,[b,a]),ba);
bc.get(pipe,[c,a]);assert.equal(bc.summary().entries,2);
assert.notEqual(bc.get(pipe,[a,b]),ba);bc.clear();assert.equal(bc.summary().entries,0);
console.log('PASS bind identity, order, LRU cap and clear');
const ops=new GPUOps(device);
const calls=[];
const encoder={beginComputePass(){return {setPipeline(p){this.p=p;},setBindGroup(i,b){this.b=b;},dispatchWorkgroups(...dims){calls.push({p:this.p,b:this.b,dims});},end(){}};}};
const linear=(name)=>({name,inDim:96,outDim:19,groupSize:32,groups:3,packed:device.createBuffer({size:912,usage:1}),scales:device.createBuffer({size:116,usage:1})});
const k=linear('k'),v=linear('v'),x=device.createBuffer({size:96*4,usage:1});
assert(ops.canPair(k,v,1));assert(!ops.canPair(k,v,8));assert(!ops.canPair(k,{...v,groupSize:16},1));
const g=[];const [yk,yv]=ops.pairedW4(encoder,k,v,x,1,g);const act=ops.pairedW4(encoder,k,v,x,1,g,true);
assert.equal(calls.length,2);assert.equal(calls[0].b.entries.length,8);assert.equal(calls[1].b.entries.length,7);
assert.deepEqual(calls[0].dims,[2,1]);assert.equal(yk.size,76);assert.equal(yv.size,76);assert.equal(act.size,76);
assert.equal(g.length,0);assert.equal(ops.uniforms.summary().hits,1);
ops.releaseAll([yk,yv,act]);ops.dispose();
for(const l of [k,v]){l.packed.destroy();l.scales.destroy();}x.destroy();
assert.equal(created,destroyed);
console.log('PASS actual GPUOps paired dispatch, binding counts, scratch ownership, disposal (mock device)');
