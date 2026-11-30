import { compare, parity, fixture } from './phase3e-metrics.mjs';
import { Gemma4WebGPU as Turbo } from './gemma4-webgpu.js?v=turbo-phase3d-vector';
import { Gemma4WebGPU as Reference } from '../custom-webgpu/gemma4-webgpu.js?v=0.1.1';
import { CorePlusW4PleShardReader, readF32, validateShaders } from './gpu-runtime.js?v=turbo-phase3d-vector';
import { TurboHeadReader } from './head-reader.js?v=turbo-phase3d-vector';

const $ = id => document.getElementById(id);
const log = s => { $('log').textContent += s + '\n'; };
const short = [2,105,2364,107,155122,12705,20124,528,886,13315,236761,106,107,105,4368,107];
const sequence = fixture(short.slice(4,11), 640);
const checkpoints = [511,512,513,638,639,640];
const report = { version:'phase3e-1', userAgent:navigator.userAgent, tests:[], thresholds:{rmse:0.01,maxAbs:0.15}, fixture:{short, sequence, checkpoints} };
const references = new Map();
let currentDevice;
function record(id, status, details) {
    report.tests.push({id,status,details});
    log(`${status} ${id}: ${JSON.stringify(details)}`);
}
function check(id, condition, details) { record(id,condition?'PASS':'FAIL',details); }
function comparison(id,a,b,quantized=false) {
    const m = compare(a,b);
    record(id,quantized?'MEASURED':parity(m)?'PASS':'FAIL',m);
}
async function filesFor(input, format) {
    const files = Array.from($(input).files);
    for (const f of files.filter(x=>x.name==='manifest.json')) {
        const manifest = JSON.parse(await f.text());
        if (manifest.format !== format) continue;
        const root = f.webkitRelativePath.slice(0,-f.name.length);
        return {manifest, file:f, files, map:new Map(files.filter(x=>x.webkitRelativePath.startsWith(root)).map(x=>[x.webkitRelativePath.slice(root.length),x]))};
    }
    throw new Error(`Missing ${format} manifest`);
}
// Track actual createBuffer/destroy calls, not physical GPU memory. Keep native device/queue identities.
function track(device) {
    const create = device.createBuffer.bind(device);
    const live = new Map();
    let created=0, destroyed=0, bytes=0;
    device.createBuffer = descriptor => {
        const b = create(descriptor), destroy = b.destroy.bind(b);
        live.set(b,{size:b.size,label:b.label}); created++; bytes+=b.size;
        b.destroy = () => {
            if (live.delete(b)) { destroyed++; bytes-=b.size; }
            return destroy();
        };
        return b;
    };
    return () => ({created,destroyed,live:live.size,bytes,remaining:Array.from(live.values()).slice(0,20)});
}
async function evaluate(model, ids, pos, compact=false) {
    const h = await model.forward(ids,pos);
    try {
        const logits = await model.logits(h);
        const hidden = await readF32(model.device,h,1536);
        const result = compact ? await model.compactLogits(h) : null;
        // Self-comparison checks finite values, CPU argmax and non-degenerate distribution.
        const m = compare(logits,logits);
        if (Math.max(...hidden) === Math.min(...hidden) || logits.every(x=>x===logits[0])) throw new Error('Degenerate output');
        compare(hidden,hidden);
        if (result) check('E04 GPU argmax',result.nextTokenId===m.bestA && Math.abs(result.value-logits[m.bestA])<=0.001,{position:pos+ids.length,gpu:result.nextTokenId,cpu:m.bestA,error:Math.abs(result.value-logits[m.bestA])});
        return {logits,hidden};
    } finally { h.destroy(); }
}
function cacheCheck(model,pos) {
    const active = model.caches.filter(Boolean);
    const layout = active.map(c=>({length:c.length,capacity:c.capacity,headDim:c.headDim,sliding:c.sliding}));
    const valid = active.length===15 && active.every(c=>c.length===pos && c.capacity===(c.sliding?639:pos>512?1024:512));
    check('E08 cache layout',valid,{pos,layout});
    check('E09 shared KV',model.shared.sliding===model.caches[13] && model.shared.full===model.caches[14] && model.caches.slice(15).every(c=>c===null),{pos});
}
async function withModel(kind,bits,core,ple,distribution,fn) {
    const adapter = await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
    if (!adapter) throw new Error('No GPU adapter');
    const device = await adapter.requestDevice(); currentDevice=device;
    const errors=[];
    device.addEventListener('uncapturederror',e=>{errors.push(e.error.message);log('GPU ERROR '+e.error.message);});
    let model, summary;
    device.pushErrorScope('validation');
    try {
        summary=track(device);
        const reader=await CorePlusW4PleShardReader.fromFiles(bits?distribution.map.get('core-no-head.safetensors'):core,ple.file,ple.files.filter(f=>f.name.endsWith('.bin')));
        const headReader=bits?new TurboHeadReader(distribution.manifest,distribution.map,bits):null;
        if (kind==='Turbo') await validateShaders(device,log);
        model=new (kind==='Turbo'?Turbo:Reference)(device,reader,{maxSeq:1024,headReader,log});
        await model.load();
        await fn(model);
        await device.queue.onSubmittedWorkDone();
    } finally {
        try {
            model?.dispose();
            await device.queue.onSubmittedWorkDone();
            if (summary) { const s=summary(); check(`E11 ${kind} ${bits||'BF16'} buffer destroy balance`,s.live===0,s); }
            const validation = await device.popErrorScope();
            if (validation) errors.push(validation.message);
            check(`GPU validation ${kind} ${bits||'BF16'}`,errors.length===0,errors);
        } finally { device.destroy(); currentDevice=null; }
    }
}
async function boundaryRun(model,kind) {
    model.resetCache();
    let pos=0;
    for (const end of checkpoints) {
        // Reference needs bounded chunks too; same chunk schedule for both models.
        while (end-pos>128) {
            const h=await model.forward(sequence.slice(pos,pos+128),pos); h.destroy(); pos+=128;
        }
        const out=await evaluate(model,sequence.slice(pos,end),pos,kind==='Turbo'); pos=end;
        if (kind==='Reference') references.set(end,out);
        else {
            comparison(`E06/E07 BF16 logits @${end}`,references.get(end).logits,out.logits);
            comparison(`E06/E07 BF16 hidden @${end}`,references.get(end).hidden,out.hidden);
            cacheCheck(model,end);
            if (end===640) references.set('turbo-long',out);
        }
    }
}
async function run() {
    const core=$('core').files[0];
    if (!core) throw new Error('Select original core.safetensors');
    const ple=await filesFor('ple','gemma4-ple-w4-sharded-v1');
    const dist=await filesFor('turbo','gemma4-turbo-head-v1');
    if (!ple.manifest.complete || !dist.map.has('core-no-head.safetensors')) throw new Error('Incomplete distribution');
    await withModel('Reference',0,core,ple,dist,async m=>{
        references.set('reference-short',await evaluate(m,short,0));
        await boundaryRun(m,'Reference');
    });
    await withModel('Turbo',0,core,ple,dist,async m=>{
        const base=await evaluate(m,short,0,true); references.set('turbo-short',base);
        comparison('E01 short logits',references.get('reference-short').logits,base.logits);
        comparison('E01 short hidden',references.get('reference-short').hidden,base.hidden);
        await boundaryRun(m,'Turbo');
        m.resetCache();
        const one=await evaluate(m,sequence,0,true);
        comparison('E05 partitioned vs automatic block logits',references.get('turbo-long').logits,one.logits);
        comparison('E05 partitioned vs automatic block hidden',references.get('turbo-long').hidden,one.hidden);
        cacheCheck(m,640);
        m.resetCache();
        const again=await evaluate(m,short,0,true);
        comparison('E10 reset logits',base.logits,again.logits);
        comparison('E10 reset hidden',base.hidden,again.hidden);
    });
    for (const bits of [8,4]) await withModel('Turbo',bits,core,ple,dist,async m=>{
        const out=await evaluate(m,short,0,true);
        comparison(`E0${bits===8?2:3} INT${bits} logits`,references.get('turbo-short').logits,out.logits,true);
        comparison(`E0${bits===8?2:3} INT${bits} hidden`,references.get('turbo-short').hidden,out.hidden,true);
    });
}
$('run').onclick=async()=>{
    $('run').disabled=true; $('save').disabled=true; $('log').textContent=''; report.tests=[]; references.clear();
    report.started=new Date().toISOString();
    try { await run(); report.completed=true; report.passed=!report.tests.some(t=>['FAIL','ERROR'].includes(t.status)); } catch(e) { record('execution','ERROR',String(e.stack||e)); report.completed=false; report.passed=false; }
    finally { currentDevice?.destroy(); references.clear(); report.finished=new Date().toISOString(); log(`Completed: ${report.completed}; failures: ${report.tests.filter(t=>['FAIL','ERROR'].includes(t.status)).length}`); $('save').disabled=false; $('run').disabled=false; }
};
$('save').onclick=()=>{
    const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
    const a=document.createElement('a'); a.href=url; a.download='gemma4-phase3e-report.json'; a.click(); setTimeout(()=>URL.revokeObjectURL(url),10000);
};
