import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
globalThis.GPUBufferUsage = {QUERY_RESOLVE:1,COPY_SRC:2,COPY_DST:4,MAP_READ:8};
globalThis.GPUMapMode = {READ:1};
const source = await readFile(new URL('./gpu-runtime.js', import.meta.url), 'utf8');
const {GPUProfiler,profileEncoder,profileGroup,summarizeTimestamps} = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
const records = [{group:'MLP',label:'w4'},{group:'LM Head',label:'quant-head'},{group:'MLP',label:'w4'}];
const ticks = new BigUint64Array([100n,1000100n,2000100n,5000100n,6000100n,8000100n]);
assert.deepEqual(summarizeTimestamps(records,ticks),{groups:{MLP:3,'LM Head':3},kernels:{w4:3,'quant-head':3},totalMs:6,spanMs:8,passes:3,zeroPasses:0,inputPassMs:0,forwardBlocks:[]});
assert.throws(()=>summarizeTimestamps([records[0]],new BigUint64Array([2n,1n])),/order/);
assert.equal(summarizeTimestamps([records[0]],new BigUint64Array([2n,2n])).zeroPasses,1);
console.log('PASS timestamp aggregation, nanoseconds to ms, zero duration and invalid order');
let destroyed = 0, mapped = false, submitted = 0, resolved = 0;
const device = {
    features:new Set(['timestamp-query']),
    createQuerySet({count}) {return {count,destroy(){destroyed++;}};},
    createBuffer({size}) {return {data:new ArrayBuffer(size),async mapAsync(){mapped=true;},getMappedRange(){assert(mapped);return this.data;},unmap(){mapped=false;},destroy(){destroyed++;}};},
    createCommandEncoder(){return {
        beginComputePass(desc){return desc;},
        resolveQuerySet(q,first,count,buffer,offset){assert.equal(first,0);assert.equal(offset,0);resolved=count;new BigUint64Array(buffer.data).set([1n,1000001n]);},
        copyBufferToBuffer(src,a,dst,b,n){new Uint8Array(dst.data,b,n).set(new Uint8Array(src.data,a,n));},
        finish(){return {};}
    };},
    queue:{submit(){submitted++;}}
};
const profiler = new GPUProfiler(device,2);
profiler.start();
assert.throws(()=>profiler.start(),/already active/);
const encoder=profileEncoder(device,'Attention');
profileGroup(encoder,'MLP');
const desc=profiler.pass(encoder,'MLP','w4');
assert.equal(desc.timestampWrites.beginningOfPassWriteIndex,0);
assert.equal(desc.timestampWrites.endOfPassWriteIndex,1);
assert.throws(()=>profiler.pass(encoder,'MLP','w4'),/capacity/);
const sample=await profiler.collect();
assert.equal(sample.totalMs,1);assert.equal(sample.groups.MLP,1);
assert.equal(resolved,2);assert.equal(submitted,1);assert.equal(mapped,false);
profiler.start();assert.equal(profiler.records.length,0);profiler.dispose();assert.equal(destroyed,3);
assert.throws(()=>new GPUProfiler({features:new Set()}),/not enabled/);
console.log('PASS query indexing, bounded capacity, resolve/readback, reuse and disposal (mock GPU)');
