import { assertTurboBuild } from "../build-info.js";
import { parameterIOStats } from "../parameter-io.js";
import { runReliabilityProbe } from "./reliability-probe.js";
import { Gemma4WebGPU } from "../gemma4-webgpu.js";
import { CorePlusW4PleShardReader } from "../gpu-runtime.js";
import { loadBundled } from "../bundled-loader.js";
import { TurboHeadReader } from "../head-reader.js";
import { Gemma4Tokenizer } from "../standalone-tokenizer.js";
import { applyPrefillProfile } from "../prefill-profile.js";
import { PRECISION_PRESETS, PRECISION_LABELS } from "../precision-config.js";
import { runKVSelfTest } from "./kv-self-test.js";
import { runProjectionSelfTest } from "./projection-self-test.js";
import { compareLogits } from "./mixed-metrics.js";
import { FINAL_SUITES, sameIds, checkPrecision, validateFixture, runFinalCompact, runFinalStress } from "./final-validation.js";

export const TURBO_BUILD = assertTurboBuild();

const presets = PRECISION_PRESETS;
const labels = PRECISION_LABELS;

const $ = id => document.getElementById(id);
const key = "gemma4-turbo-final-report-v1";
const progressKey = key + "-progress";
const previousFailureKey = key + "-previous-failure";
let report = null, busy = false, stop = false;
let lockedControls = [];
const defaultModes = new Set(["reference", "native", "nativeTile", "native8", "nativeTile8"]);
for (const [mode, label] of Object.entries(labels).sort(([a],[b]) => a === "reference" ? -1 : b === "reference" ? 1 : 0)) {
    const l=document.createElement("label"), input=document.createElement("input");
    input.type="checkbox"; input.value=mode; input.checked=defaultModes.has(mode); input.disabled=false;
    l.append(input, document.createTextNode(label)); $("modes").append(l);
}
function sync() {
    $("remote-fields").hidden=$("source").value!=="remote";
    $("local-fields").hidden=$("source").value!=="local";
    $("stress-fields").hidden=!$("stress").checked && !$("stress-only").checked;
}
function selectSuite() {
    const suite = $("suite").value;
    const custom = suite === "custom";
    const iphone = suite === "iphone";
    const selected = custom ? defaultModes : new Set(FINAL_SUITES[suite]);
    for (const input of $("modes").querySelectorAll("input")) {
        input.checked = selected.has(input.value);
        input.disabled = !custom && (!iphone || !FINAL_SUITES.iphone.includes(input.value));
    }
    for (const id of ["bits", "profile", "integer-dot", "context", "forced", "quality", "new-tokens", "stress-only", "stress"]) {
        $(id).disabled = !custom;
    }
    if (!custom) {
        $("bits").value = "8";
        $("profile").value = "wideDot4";
        $("integer-dot").value = "auto";
        $("context").value = "550";
        $("forced").value = "24";
        $("new-tokens").value = "128";
    }
    $("quality").checked = !iphone;
    $("stress-only").checked = false;
    $("stress-only").disabled = !custom && !iphone;
    $("stress").checked = iphone;
    if (iphone) {
        $("agents").value = "5";
        $("rounds").value = "4";
        $("stress-context").value = "550";
        $("budget").value = "192";
    }
    $("suite-description").textContent = iphone
        ? "Two INT8-KV native modes, two compact passes per mode; no full logits or quality prompts. The all-in mode also runs multi-state stress. For recovery, select only all-in and Stress only."
        : custom
            ? "Configurable comparison of supported release modes, including experimental INT8 projection."
            : "Fresh FP32 full-logit oracle and two INT8-KV native candidates. Quality prompts run on candidates; compare with the saved historical reference.";
    sync();
}
$("suite").onchange = selectSuite;
$("source").onchange=sync; $("stress").onchange=sync; $("stress-only").onchange=sync;
selectSuite();
// Restore the last run's suite and exact stress selections on a reload; local
// file selections themselves cannot be restored by browser scripts.
try {
    const previous = JSON.parse(localStorage.getItem(key));
    const settings = previous?.settings;
    if (settings && ["mac", "iphone", "custom"].includes(settings.suite)) {
        $("suite").value = settings.suite;
        selectSuite();
        for (const [id, value] of Object.entries({source: settings.source, remote: settings.remote, bits: settings.bits,
            profile: settings.profile, "integer-dot": settings.integerDot, context: settings.context, forced: settings.forced,
            "new-tokens": settings.newTokens, agents: settings.agents, rounds: settings.rounds,
            "stress-context": settings.stressContext, budget: settings.budget})) {
            if (value !== undefined) $(id).value = value;
        }
        for (const [id, value] of Object.entries({quality: settings.quality, stress: settings.stress, "stress-only": settings.stressOnly})) {
            $(id).checked = Boolean(value);
        }
        for (const input of $("modes").querySelectorAll("input")) input.checked = settings.modes?.includes(input.value) ?? false;
        if (!$("modes").querySelector("input:checked")) selectSuite();
        sync();
    }
} catch (error) { console.warn("Settings restore failed", error); }
function log(message) {
    $("log").textContent += message + "\n";
    $("log").scrollTop=$("log").scrollHeight;
}
log(`WGSL Turbo ${TURBO_BUILD} — build verified`);
function persist() {
    try { localStorage.setItem(key, JSON.stringify(report)); }
    catch(error) { console.warn("Partial report could not be saved", error); }
}
function progress(text) {
    report.progress={time:new Date().toISOString(), text}; log(text); persist();
}
function readLastReport() {
    const saved = JSON.parse(localStorage.getItem(key));
    if (!saved) return null;
    const latest = JSON.parse(localStorage.getItem(progressKey));
    if (latest?.start === saved.start && latest.progress?.time > (saved.progress?.time ?? "")) {
        saved.progress = latest.progress;
    }
    return saved;
}
function begin(kind) {
    if (busy) throw new Error("Test already running");
    try {
        const previous = readLastReport();
        if (previous && ["running", "fail", "partial-failure"].includes(previous.status)) {
            localStorage.setItem(previousFailureKey, JSON.stringify(previous));
        }
    } catch (error) { console.warn("Previous failure archive unavailable", error); }
    busy=true; stop=false; $("run").disabled=true; $("kernels").disabled=true; $("stop").disabled=kind!=="model"; $("restore").disabled=true;
    $("save").disabled = true;
    $("restore-previous").disabled = true;
    lockedControls = Array.from(document.querySelectorAll("input, select"), control => [control, control.disabled]);
    for (const [control] of lockedControls) control.disabled = true;
    $("log").textContent="";
    report={format:"gemma4-mixed-precision-v1", kind, start:new Date().toISOString(), userAgent:navigator.userAgent, status:"running", cases:[], engines:{}, errors:[]};
    persist();
}
function finish(status) {
    report.status=status; report.end=new Date().toISOString(); persist();
    busy=false; $("run").disabled=false; $("kernels").disabled=false; $("stop").disabled=true; $("restore").disabled=false;
    $("save").disabled = false;
    $("restore-previous").disabled = false;
    for (const [control, disabled] of lockedControls) control.disabled = disabled;
    lockedControls = [];
    log(status.toUpperCase());
}
function save() {
    if (!report) return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}));
    const a=document.createElement("a"); a.href=url; a.download=`gemma4-turbo-${report.settings?.suite ?? "custom"}-${report.kind}-${Date.now()}.json`; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$("save").onclick=save;
$("restore").onclick = () => {
    try {
        report = readLastReport();
        if (report) $("log").textContent = JSON.stringify(report, null, 2);
        else log("No saved report.");
    } catch (error) { log(String(error)); }
};
$("restore-previous").onclick = () => {
    try {
        const previous = JSON.parse(localStorage.getItem(previousFailureKey));
        if (previous) {
            report = previous;
            $("log").textContent = JSON.stringify(report, null, 2);
        } else log("No archived failed/interrupted report.");
    } catch (error) { log(String(error)); }
};
$("stop").onclick=()=>{stop=true; log("Stop requested; finishing current operation.");};
function checkStop() { if(stop) throw new Error("STOP_REQUESTED"); }

$("kernels").onclick=async()=>{
    begin("kernels");
    try {
        report.build = assertTurboBuild();
        const record=(type, result)=>{report.cases.push({type,...result}); log(`PASS ${type}: ${JSON.stringify(result)}`); persist();};
        await runKVSelfTest(progress, result=>record("attention",result),"portable");
        await runProjectionSelfTest(result=>record("projection",result),progress);
        const nativeAdapter = await navigator.gpu.requestAdapter();
        if (!nativeAdapter?.features.has("shader-f16")) throw new Error("Native FP16 shader-f16 unavailable");
        await runKVSelfTest(progress,result=>record("native-attention",result),"portable",true);
        await runProjectionSelfTest(result=>record("native-projection",result),progress,true);
        finish("pass");
    } catch(error) {report.errors.push(String(error.stack??error)); log(String(error.stack??error)); finish("fail");}
};
async function manifestFiles(files, format) {
    for (const file of files.filter(f=>f.name==="manifest.json")) {
        const manifest=JSON.parse(await file.text());
        if(manifest.format!==format) continue;
        const root=file.webkitRelativePath.slice(0,-file.name.length);
        const related=files.filter(f=>f.webkitRelativePath.startsWith(root));
        return {manifest, file, related, map:new Map(related.map(f=>[f.webkitRelativePath.slice(root.length),f]))};
    }
    throw new Error("Missing "+format);
}
async function sourceFiles(settings) {
    if(settings.source==="bundled") return loadBundled(settings.bits);
    if(settings.source==="remote") {
        const base=new URL(settings.remote.replace(/\/+$/, "") + "/");
        if(base.protocol!=="https:") throw new Error("HTTPS required");
        return loadBundled(settings.bits,base);
    }
    const turbo=await manifestFiles(Array.from($("turbo").files),"gemma4-turbo-head-v1");
    const ple=await manifestFiles(Array.from($("ple").files),"gemma4-ple-w4-sharded-v1");
    const core=turbo.map.get(turbo.manifest.core);
    if(!core || !ple.manifest.complete) throw new Error("Incomplete model distribution");
    return {reader:await CorePlusW4PleShardReader.fromFiles(core,ple.file,ple.related.filter(f=>f.name.endsWith(".bin"))),headReader:new TurboHeadReader(turbo.manifest,turbo.map,settings.bits)};
}
function trackBuffers(device) {
    let bytes=0, peakBytes=0, created=0, destroyed=0, incomplete=false, supported=false;
    const live = new WeakMap();
    const records = new Map();
    const create=device.createBuffer.bind(device);
    const wrapper=descriptor=>{
        const buffer=create(descriptor); const destroy=buffer.destroy.bind(buffer);
        created++;
        const record = {id: created, label: descriptor.label ?? "", size: buffer.size};
        live.set(buffer, record);
        records.set(record.id, record);
        bytes += buffer.size;
        peakBytes = Math.max(peakBytes, bytes);
        try {
            const wrapped = () => {
                const result = destroy();
                if (live.has(buffer)) {
                    const info = live.get(buffer);
                    bytes -= info.size;
                    records.delete(info.id);
                    live.delete(buffer);
                    destroyed++;
                }
                return result;
            };
            buffer.destroy=wrapped;
            if(buffer.destroy!==wrapped) incomplete=true;
        } catch(_) {incomplete=true;}
        return buffer;
    };
    try {device.createBuffer=wrapper;supported=device.createBuffer===wrapper;} catch(_) {}
    return (details = false) => ({supported, incomplete, bytes, peakBytes, created, destroyed,
        ...(details ? {liveCount: records.size, liveBuffers: Array.from(records.values()).slice(-64)} : {})});
}
function settingsFromUI() {
    function number(id,min,max) {const n=Number($(id).value); if(!Number.isInteger(n)||n<min||n>max) throw new Error(`Invalid ${id}`);return n;}
    const suite = $("suite").value;
    const checkedModes = Array.from($("modes").querySelectorAll("input:checked"), input => input.value);
    return {suite, source:$("source").value, remote:$("remote").value.trim(), bits:Number($("bits").value), profile:$("profile").value, integerDot:$("integer-dot").value,
        modes: suite === "custom" ? checkedModes : FINAL_SUITES[suite].filter(mode => checkedModes.includes(mode)), context:number("context",96,768), forced:number("forced",1,32), quality:$("quality").checked,
        newTokens:number("new-tokens",8,256), stress:$("stress").checked || $("stress-only").checked, stressOnly:$("stress-only").checked, agents:number("agents",1,24), rounds:number("rounds",1,12), stressContext:number("stress-context",32,900), budget:number("budget",0,2048)};
}
const qualityPrompts=[
    {id:"ja-dialogue",prompt:"あなたは気の利く友人です。最近忙しくて趣味の時間が取れないという相談に、自然な日本語で短く返答してください。"},
    {id:"en-dialogue",prompt:"A friend says: I started learning piano, but I feel frustrated. Reply naturally in two short English sentences."},
    {id:"math",prompt:"17×23を計算してください。答えの数値だけを書いてください。",expected:"391"},
    {id:"logic",prompt:"All ravens are birds. No birds are mammals. Is a raven a mammal? Answer only YES or NO.",expected:"NO"},
    {id:"json",prompt:'Output only a JSON object with keys "name" and "count". The name is "mio" and count is the integer 3.',expectedJson:{name:"mio",count:3}},
    {id:"reasoning",prompt:"A train travels 60 km in 45 minutes. What is its average speed in km/h? Explain briefly.",thinking:true,expectedContains:"80"}
];
function qualityCheck(item,text) {
    const clean=text.trim();
    if(item.expected!==undefined) return clean===item.expected;
    if(item.expectedContains!==undefined) return clean.includes(item.expectedContains);
    if(item.expectedJson) {try {const o=JSON.parse(clean); return Object.keys(o).length===2&&o.name===item.expectedJson.name&&o.count===item.expectedJson.count;}catch(_){return false;}}
    return null;
}
function fixture(length,salt=0) {
    const pattern=[2364,155122,12705,20124,528,886,13315,236761,107];
    return [2,...Array.from({length:length-1},(_,i)=>pattern[(i+salt)%pattern.length])];
}
async function numericCase(model,settings,entry,reference) {
    model.resetCache();
    const prompt=fixture(settings.context);
    let pos=prompt.length;
    const steps=[];
    let input=prompt;
    for(let step=0;step<=settings.forced;step++) {
        checkStop(); progress(`${entry.mode}: full logits step ${step}/${settings.forced}`);
        const t=performance.now();
        const result=await model.greedy(input,step===0?0:pos-1,{compact:false});
        const elapsedMs=performance.now()-t;
        const logits=result.logits;
        if(!reference.logits[step]) {reference.logits[step]=logits; reference.ids[step]=result.nextTokenId;}
        const comparison=compareLogits(reference.logits[step],logits);
        steps.push({step,position:step===0?prompt.length:pos,elapsedMs,comparison,forcedNext:reference.ids[step]});
        entry.numerical={promptTokens:prompt,forcedIds:reference.ids.slice(0,settings.forced),steps}; persist();
        if(step<settings.forced) {input=[reference.ids[step]];pos++;}
    }
}
// Identical teacher-forced tokens and compact GPU argmax. No full-logit CPU readback.
async function compactCase(model, settings, entry, reference) {
    model.resetCache();
    const prompt = fixture(settings.context);
    const steps = [];
    let input = prompt;
    for (let step = 0; step <= settings.forced; step++) {
        checkStop();
        progress(`${entry.mode}: compact step ${step}/${settings.forced}`);
        const start = performance.now();
        const result = await model.greedy(input, step === 0 ? 0 : prompt.length + step - 1, {compact: true});
        steps.push({step, elapsedMs: performance.now() - start, nextTokenId: result.nextTokenId, argmaxMatch: result.nextTokenId === reference.ids[step]});
        entry.compact = {steps, cache: model.cacheSummary()};
        persist();
        input = [reference.ids[step]];
    }
    const decodeMs = steps.slice(1).map(x => x.elapsedMs);
    entry.compact.tokensPerSecond = decodeMs.length * 1000 / decodeMs.reduce((a,b) => a+b,0);
}
async function generateCase(model,tokenizer,item,maxNewTokens) {
    const encoded=tokenizer.encodeChat([{role:"user",content:item.prompt}],{addGenerationPrompt:true,enableThinking:Boolean(item.thinking)});
    const ids=Array.from(encoded.ids); model.resetCache();
    const stopIds=tokenizer.stopTokenIds();
    const t=performance.now();
    let result=await model.greedy(ids,0,{compact:true});
    const prefillMs=performance.now()-t;
    const tokens=[], decodeMs=[];
    let ended="maxNewTokens";
    for(let step=0;step<maxNewTokens;step++) {
        checkStop();
        const next=result.nextTokenId;
        if(stopIds.has(next)) {ended="stopToken";break;}
        tokens.push(next);
        if(step+1===maxNewTokens) break;
        const start=performance.now(); result=await model.greedy([next],ids.length+step,{compact:true}); decodeMs.push(performance.now()-start);
    }
    const text=tokenizer.decode(tokens,{skipSpecialTokens:true});
    const raw=tokenizer.decode(tokens,{skipSpecialTokens:false});
    const totalDecode=decodeMs.reduce((a,b)=>a+b,0);
    return {...item,promptTokens:ids.length,generatedIds:tokens,text,raw,ended,automaticCheck:qualityCheck(item,text),prefillMs,decodeMs,decodeTokensPerSecond:totalDecode>0?decodeMs.length*1000/totalDecode:null,cache:model.cacheSummary()};
}
async function stressCase(model,settings,entry) {
    model.resetCache(); model.setCacheBudget(settings.budget?settings.budget*1048576:Infinity);
    const states=[], prefixes=[], rounds=[];
    let working=null;
    entry.stress={status:"running",states:settings.agents,rounds,initial:model.stateSummary()}; persist();
    try {
        for(let i=0;i<settings.agents;i++) {
            checkStop(); progress(`${entry.mode}: create state ${i+1}/${settings.agents}`);
            states.push(await model.createState());
            // Distinguish every prefix from its very first non-BOS token.
            const prefix=fixture(settings.stressContext,i); prefix[1]=1000+i;
            prefixes.push(prefix);
        }
        for(let round=0;round<settings.rounds;round++) {
            const calls=[];rounds.push(calls);
            for(let i=0;i<states.length;i++) {
                checkStop(); progress(`${entry.mode}: stress round ${round+1}, agent ${i+1}/${states.length}`);
                const prefix=prefixes[i];
                const prepared=await model.preparePrefix(prefix,{state:states[i]});
                const clone=await model.cloneState(states[i]); working=clone.state;
                const afterClone=model.stateSummary();
                const suffix=[107,2364,155122,107];
                const generated=await model.prefillWithCache([...prefix,...suffix],{state:working,compact:true});
                await model.activateState(model.defaultState); await model.releaseState(working); working=null;
                calls.push({agent:i+1,prepared,cloneBytes:clone.copiedBytes,afterClone,cache:generated.cache,afterRelease:model.stateSummary(),nextTokenId:generated.nextTokenId});
                prefix.push(...suffix.slice(0,2)); persist();
            }
        }
        entry.stress.status="pass";
    } catch(error) {
        entry.stress.status=error.name==="CacheBudgetError"?"budget-exceeded":"fail";
        entry.stress.error=String(error); persist();
        if(error.name!=="CacheBudgetError") throw error;
    } finally {
        await model.activateState(model.defaultState);
        if(working) await model.releaseState(working);
        for(const state of states) await model.releaseState(state);
        model.setCacheBudget(Infinity);
        entry.stress.final=model.stateSummary(); persist();
    }
}
async function modelCase(adapter,settings,mode,tokenizer,reference,historical) {
    const entry={mode,status:"running",precision:{...presets[mode],integerDot:settings.integerDot},quality:[],errors:[]}; report.engines[mode]=entry; persist();
    let device,model,inventory,scopes=0,intentional=false;
    try {
        checkStop(); progress(`${mode}: load model`);
        const needsHalf = entry.precision.activationDtype === "native-fp16" || entry.precision.kvCacheDtype === "native-fp16";
        if (needsHalf && !adapter.features.has("shader-f16")) throw new Error("shader-f16 is unavailable");
        const {reader,headReader}=await sourceFiles(settings);
        device=await adapter.requestDevice({requiredFeatures: needsHalf ? ["shader-f16"] : []});
        inventory=trackBuffers(device);
        device.lost.then(info=>{if(!intentional){entry.errors.push({deviceLost:info.reason,message:info.message});persist();}});
        device.addEventListener("uncapturederror",event=>{entry.errors.push({gpu:event.error.message});persist();});
        device.pushErrorScope("out-of-memory");scopes++;
        device.pushErrorScope("validation");scopes++;
        model=new Gemma4WebGPU(device,reader,{headReader,maxSeq:1024,...entry.precision,log:message=>log(String(message))});
        entry.parameterIOBefore = parameterIOStats();
        const t=performance.now(); await model.load(); await device.queue.onSubmittedWorkDone();
        entry.loadMs=performance.now()-t; entry.actualPrecision=model.precisionSummary(); entry.inventoryAfterLoad=inventory(); persist();
        if (settings.suite !== "custom") checkPrecision(entry.actualPrecision, entry.precision, settings.bits);
        const overrides=settings.profile==="legacy"?{block:32,fence:5}:{};
        await applyPrefillProfile(model,settings.profile,overrides); entry.profile=model.prefillProfile;
        // Warm up the selected pipeline/profile before measured runs, then clear state.
        await model.greedy(fixture(32), 0, {compact: true});
        model.resetCache();
        const checkpoint = (text, visible = true) => {
            report.progress = {time: new Date().toISOString(), text, inventory: inventory(), parameterIO: parameterIOStats()};
            if (visible) {
                log(text);
                persist();
            } else {
                // Keep exact decode progress without serializing the full growing
                // report twice per token on memory-constrained devices.
                try {localStorage.setItem(progressKey, JSON.stringify({start: report.start, progress: report.progress}));}
                catch (error) {console.warn("Progress checkpoint could not be saved", error);}
            }
        };
        const failureContext = () => ({progress: report.progress, lastFailure: model.lastFailure, inventory: inventory(true), parameterIO: parameterIOStats()});
        const hooks = {checkStop, checkpoint, persist, inventory, fixture, failureContext, ioStats: parameterIOStats};
        if (settings.suite === "iphone" && mode === "nativeTile8") {
            // Keep only a small crash checkpoint on each prefill block; no extra GPU fence.
            model.onDiagnostic = event => {
                if (intentional || event.event === "device-lost") return;
                report.progress = {time: new Date().toISOString(), text: report.progress?.text, engineEvent: event,
                    inventory: inventory(), parameterIO: parameterIOStats()};
                try { localStorage.setItem(progressKey, JSON.stringify({start: report.start, progress: report.progress})); }
                catch (error) { console.warn("Block checkpoint failed", error); }
            };
            checkpoint(`${mode}: injected retry + PLE release probe`);
            entry.reliabilityProbe = await runReliabilityProbe(model, fixture(32), inventory, {network: settings.source !== "local"});
            persist();
            if (entry.reliabilityProbe.status !== "pass") {
                throw new Error(`Reliability probe: ${entry.reliabilityProbe.status}`);
            }
            log(`${mode}: PASS injected retry / PLE release, delta ${entry.reliabilityProbe.bufferDelta} bytes`);
        }
        if (settings.suite === "iphone") {
            if (!settings.stressOnly) await runFinalCompact(model, settings, entry, historical, hooks);
        } else if (!settings.stressOnly) {
            await numericCase(model,settings,entry,reference);
            if (settings.suite === "mac" && mode === "reference") {
                entry.historicalArgmaxMatch = sameIds(reference.ids, historical.expectedIds);
            }
            entry.inventoryAfterNumerical=inventory(); persist();
            await compactCase(model,settings,entry,reference);
        }
        if(!settings.stressOnly && settings.quality && (settings.suite !== "mac" || mode !== "reference")) for(const item of qualityPrompts) {
            progress(`${mode}: quality ${item.id}`);
            const sample=await generateCase(model,tokenizer,item,settings.newTokens);
            if (settings.suite === "mac") {
                const prior = historical.qualityIds[item.id];
                sample.historicalReferenceMatch = prior ? sameIds(sample.generatedIds, prior) : null;
            }
            entry.quality.push(sample); log(`${item.id}: ${sample.text}`); persist();
        }
        if (settings.suite === "iphone" && mode === "nativeTile8") {
            await runFinalStress(model, settings, entry, hooks);
        } else if (settings.suite === "custom" && settings.stress) {
            await stressCase(model,settings,entry);
        }
        await device.queue.onSubmittedWorkDone(); entry.finalCache=model.stateSummary(); entry.finalScratch=model.ops.scratch.summary(); entry.finalOptimization=model.ops.optimizationSummary(); entry.inventoryBeforeDispose=inventory();
        while(scopes){const e=await device.popErrorScope();scopes--;if(e) entry.errors.push({scope:e.message});}
        if(entry.errors.length) throw new Error("GPU errors: "+JSON.stringify(entry.errors));
        entry.status="complete";
    } catch (error) {
        entry.status = stop ? "stopped" : "fail";
        entry.failureAt = entry.stress?.failedAt ?? {progress: report.progress, lastFailure: model?.lastFailure, inventory: inventory?.(true), parameterIO: parameterIOStats()};
        entry.errors.push(`${error.name ?? "Error"}: ${error.message ?? error}\n${error.stack ?? ""}`);
        persist();
        throw error;
    }
    finally {
        if(device) {
            while(scopes){try{const e=await device.popErrorScope();if(e)entry.errors.push({scope:e.message});}catch(_){}scopes--;}
            try {
                model?.dispose();
                entry.inventoryAfterDispose = inventory?.(true);
                entry.parameterIOAfter = parameterIOStats();
                const stats = entry.inventoryAfterDispose;
                if (stats?.supported && !stats.incomplete && stats.bytes !== 0) {
                    entry.errors.push(`Tracked GPU buffers remain after dispose: ${stats.bytes} bytes`);
                    entry.status = "fail";
                }
            } catch (error) {
                entry.status = "fail";
                entry.errors.push(`${error.name ?? "Error"}: ${error.message ?? error}\n${error.stack ?? ""}`);
                throw error;
            } finally {
                intentional = true;
                device.destroy();
                persist();
            }
        }
        persist();
    }
}
$("run").onclick=async()=>{
    begin("model");
    try {
        report.build = assertTurboBuild();
        const settings=settingsFromUI();
        if (!settings.modes.length || (settings.suite !== "iphone" && !settings.stressOnly && !settings.modes.includes("reference"))) throw new Error("Select modes; FP32 reference is required for numerical comparison");
        if (settings.suite === "iphone" && settings.stressOnly && (settings.modes.length !== 1 || settings.modes[0] !== "nativeTile8")) {
            throw new Error("iPhone Stress only requires only Native tile + INT8 KV (all-in) selected");
        }
        report.settings=settings; persist();
        let historical = null;
        if (settings.suite !== "custom") {
            const response = await fetch(new URL("./final-reference-fixture.json", import.meta.url), {cache: "no-store"});
            if (!response.ok) throw new Error(`Historical fixture HTTP ${response.status}`);
            historical = await response.json();
            validateFixture(historical, settings, fixture(settings.context));
            report.historicalReference = {source: historical.source, sourceStart: historical.sourceStart, sourceSettings: historical.sourceSettings, expectedIds: historical.expectedIds};
            if (settings.suite === "iphone" && settings.stressContext + settings.rounds * 24 + 16 > 1024) {
                throw new Error("Stress context + rounds * 24 + 16 exceeds maxSeq=1024");
            }
            persist();
        }
        const adapter=await navigator.gpu?.requestAdapter({powerPreference:"high-performance"}); if(!adapter)throw new Error("No WebGPU adapter");
        report.shaderF16 = adapter.features.has("shader-f16");
        if (settings.suite !== "custom" && !report.shaderF16) throw new Error("Final suite requires shader-f16");
        report.adapter=adapter.info?{vendor:adapter.info.vendor,architecture:adapter.info.architecture,device:adapter.info.device,description:adapter.info.description}:null;
        const tokenizer=settings.stressOnly || settings.suite === "iphone" ? null : await Gemma4Tokenizer.fromDirectory("../../tokenizer/gemma4");
        const reference={logits:[],ids:[]};
        // Load and destroy one GPU device/model per mode. Never hold two copies.
        for(const mode of settings.modes) {
            try{
                const fresh = await navigator.gpu.requestAdapter({powerPreference:"high-performance"});
                if (!fresh) throw new Error("No WebGPU adapter");
                await modelCase(fresh,settings,mode,tokenizer,reference,historical);
            }
            catch(error) {
                if (!report.engines[mode]) report.engines[mode] = {mode, status: "fail", errors: [String(error.stack ?? error)]};
                else if (report.engines[mode].status === "complete") {
                    report.engines[mode].status = "fail";
                    report.engines[mode].errors.push(String(error.stack ?? error));
                }
                persist();
                log(`${mode}: ${error.message}`);
                if(mode === "reference" || stop) throw error;
            }
        }
        if (settings.suite === "iphone") {
            const native = report.engines.native8?.finalCompact;
            const tiled = report.engines.nativeTile8?.finalCompact;
            const allIn = report.engines.nativeTile8;
            if (native?.runs.length === 2 && tiled?.runs.length === 2 && report.engines.native8.status === "complete" && report.engines.nativeTile8.status === "complete") {
                const ids = run => run.steps.map(step => step.nextTokenId);
                report.standardVsNativeTile = {
                    pairedArgmaxMatches: native.runs.map((run, i) => ids(run).filter((id, j) => id === ids(tiled.runs[i])[j]).length),
                    stepsPerRun: settings.forced + 1,
                    nativeMeanPrefillMs: native.meanPrefillMs,
                    tiledMeanPrefillMs: tiled.meanPrefillMs,
                    nativeDecodeTokensPerSecond: native.tokensPerSecond,
                    tiledDecodeTokensPerSecond: tiled.tokensPerSecond
                };
            }
            report.finalStressPassed = allIn?.stress?.status === "pass";
            persist();
        }
        finish(settings.modes.every(mode => report.engines[mode]?.status === "complete") ? "complete" : "partial-failure");
    } catch(error) {report.errors.push(String(error.stack??error));log(String(error.stack??error));finish(stop?"stopped":"fail");}
};
