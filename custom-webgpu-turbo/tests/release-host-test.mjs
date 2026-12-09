import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
globalThis.GPUBufferUsage={STORAGE:1,COPY_DST:2,COPY_SRC:4,UNIFORM:8};
const {GPUOps}=await import('../gpu-runtime.js');
const {assertTurboBuild}=await import('../build-info.js');
const {resolvePrecisionPreset}=await import('../precision-config.js');
const {BoundedReadCache}=await import('../parameter-io.js');
const configs={native:['native-fp16','fp32','native-fp16'],native8:['native-fp16','fp32','int8'],nativeTile:['native-fp16','fp16','native-fp16'],nativeTile8:['native-fp16','fp16','int8']};
const output={};
for(const [name,[activationDtype,projectionDtype,kv]] of Object.entries(configs)){
 const sources={};
 const device={features:new Set(['shader-f16']),limits:{maxComputeWorkgroupStorageSize:65536},queue:{writeBuffer(){}},createBuffer:({size})=>({size,destroy(){}}),createShaderModule({code,label}){sources[label]=createHash('sha256').update(code.replace(/\s+/g,'')).digest('hex');return {getCompilationInfo:async()=>({messages:[]})};},createComputePipeline:x=>x,createComputePipelineAsync:async x=>x};
 const ops=new GPUOps(device,{activationDtype,projectionDtype,projectionStorage:'native'});
 await ops.preparePrecision(kv,'fp32'); await ops.preparePrefillTile(16); await ops.preparePrefillTile(32); await ops.preparePrefillGate();
 for(const v of ['wide','dot4','wideDot4']) {await ops.preparePrefillVariant(v);ops.setPrefillVariant(v);await ops.prepareMixedTile(16,ops.prefillVariant.config);}
 ops.dispose();
 for(const key of ['qk','softmax','attention-out','attn-out'])delete sources[key];
 output[name]=sources;
}
const expected = JSON.parse(await readFile(new URL('./release-shader-fixture.json', import.meta.url), 'utf8'));
assert.deepEqual(output, expected);
assert.equal(assertTurboBuild(), 'turbo-1.1.0');
assert.equal(resolvePrecisionPreset('auto', true).preset, 'native8');
assert.equal(resolvePrecisionPreset('auto', false).preset, 'reference');
assert.throws(() => resolvePrecisionPreset('native8', false));
const cache = new BoundedReadCache(8);
let loads = 0;
const load = async () => { loads++; return new ArrayBuffer(4); };
const [a,b] = await Promise.all([cache.read('a',load),cache.read('a',load)]);
assert.equal(a,b); assert.equal(loads,1);
await cache.read('b',load); await cache.read('a',load); await cache.read('c',load);
assert.equal(cache.bytes,8); assert.equal(cache.entries.has('b'),false);
await cache.read('large',async()=>new ArrayBuffer(9)); assert.equal(cache.entries.has('large'),false);
await assert.rejects(cache.read('fail',async()=>{throw new Error('injected');}));
assert.equal(cache.pending.size,0); await cache.read('fail',load);
console.log('PASS 146 native WGSL source hashes (whitespace ignored), build identity, Auto presets, bounded cache / concurrent read / failure recovery. Mock GPU only.');
