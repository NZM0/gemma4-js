import * as native from "../gpu-runtime.js";
import { Gemma4WebGPU as Native } from "../gemma4-webgpu.js";
import { Gemma4Tokenizer } from "../standalone-tokenizer.js";
import { runKernelTests } from "./kernel-tests.js";
import { selectRuntime } from "../reference-runtime.js";
import { presets } from "../precision-config.js";
import { historicalF2 } from "./historical-f2.js";

const $ = id => document.getElementById(id);
const STORAGE_KEY = "gemma4-native-fp16-validation-v1";
let report = null;
let busy = false;
let tokenizer = null;

function log(message) {
    $("trace").textContent += message + "\n";
    $("trace").scrollTop = $("trace").scrollHeight;
}
function checkpoint(message) {
    if (message) {
        report.progress = { time: new Date().toISOString(), message };
        $("status").textContent = message;
        log(message);
    }
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(report));
    } catch (error) {
        if (!report.persistenceError) {
            report.persistenceError = String(error);
            log("Partial report persistence unavailable: " + error.message);
        }
    }
}
function start(kind, settings = {}) {
    busy = true;
    for (const id of ["kernel", "compare", "audit", "recover"]) $(id).disabled = true;
    $("save").disabled = false;
    $("trace").textContent = "";
    report = { format: STORAGE_KEY, kind, start: new Date().toISOString(), status: "running", userAgent: navigator.userAgent, settings, modes: {}, errors: [] };
    checkpoint("Starting " + kind);
}
function finish() {
    report.status = report.errors.length || Object.values(report.modes).some(m => m.status !== "complete" || m.tests?.some(t => !t.pass)) ? "completed-with-errors" : "complete";
    report.end = new Date().toISOString();
    checkpoint(report.status);
    busy = false;
    for (const id of ["kernel", "compare", "audit", "recover"]) $(id).disabled = false;
}
async function requestDevice(requireF16, target) {
    if (!navigator.gpu) throw new Error("WebGPU unavailable; use HTTPS or localhost.");
    // Request a fresh adapter for every mode, including the original mode.
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter");
    target.adapter = {
        vendor: adapter.info?.vendor, architecture: adapter.info?.architecture,
        description: adapter.info?.description, shaderF16: adapter.features.has("shader-f16"),
    };
    if (requireF16 && !target.adapter.shaderF16) throw new Error("shader-f16 is not supported");
    const device = await adapter.requestDevice(requireF16 ? { requiredFeatures: ["shader-f16"] } : {});
    target.deviceFeatures = Array.from(device.features);
    device.addEventListener("uncapturederror", event => {
        target.gpuErrors ??= [];
        target.gpuErrors.push(event.error.message);
        checkpoint("GPU error: " + event.error.message);
    });
    device.lost.then(info => {
        if (info.reason !== "destroyed" && target.status === "running") {
            target.deviceLost = { reason: info.reason, message: info.message };
            checkpoint("Device lost: " + info.message);
        }
    });
    return device;
}

// Logical allocation accounting; does not measure OS/driver memory or queued lifetimes.
function trackBuffers(device) {
    let supported = false;
    let incomplete = false;
    let bytes = 0;
    let peak = 0;
    let created = 0;
    let destroyed = 0;
    const originalCreate = device.createBuffer.bind(device);
    const wrapper = descriptor => {
        const buffer = originalCreate(descriptor);
        const size = buffer.size;
        bytes += size;
        peak = Math.max(peak, bytes);
        created++;
        let released = false;
        const originalDestroy = buffer.destroy.bind(buffer);
        const wrappedDestroy = () => {
            if (!released) {
                released = true;
                bytes -= size;
                destroyed++;
            }
            originalDestroy();
        };
        try {
            buffer.destroy = wrappedDestroy;
            if (buffer.destroy !== wrappedDestroy) incomplete = true;
        } catch {
            incomplete = true;
        }
        return buffer;
    };
    try {
        device.createBuffer = wrapper;
        supported = device.createBuffer === wrapper;
    } catch {}
    return () => ({ supported, incomplete, bytes: supported ? bytes : null, peakBytes: supported ? peak : null, created, destroyed });
}

async function getReader(runtime, settings, files) {
    if (settings.source === "local") {
        if (!files.core) throw new Error("Select core.safetensors (with BF16 head)");
        let manifestFile;
        for (const f of files.ple.filter(f => f.name === "manifest.json")) {
            const m = JSON.parse(await f.text());
            if (m.format === "gemma4-ple-w4-sharded-v1" && m.complete) {
                manifestFile = f;
                break;
            }
        }
        if (!manifestFile) throw new Error("Select the complete ple-w4 shard directory");
        return runtime.CorePlusW4PleShardReader.fromFiles(files.core, manifestFile, files.ple.filter(f => f.name.endsWith(".bin")));
    }
    const base = settings.source === "bundled" ? new URL("../../webgpu-distribution/", location.href).href : settings.remote;
    return runtime.CorePlusRemoteW4PleReader.fromBaseUrl(base);
}

function metrics(ref, result) {
    const a = ref.logits;
    const b = result.logits;
    if (a.length !== b.length) throw new Error("Different vocabulary size");
    let sum = 0;
    let maxAbs = 0;
    let aa = 0;
    let bb = 0;
    let ab = 0;
    for (let i = 0; i < a.length; i++) {
        if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) throw new Error("Non-finite logits at " + i);
        const delta = a[i] - b[i];
        maxAbs = Math.max(maxAbs, Math.abs(delta));
        sum += delta * delta;
        aa += a[i] * a[i];
        bb += b[i] * b[i];
        ab += a[i] * b[i];
    }
    return {
        count: a.length, maxAbs, rmse: Math.sqrt(sum / a.length), cosine: aa && bb ? ab / Math.sqrt(aa * bb) : null,
        argmaxMatch: ref.nextTokenId === result.nextTokenId,
        top10Overlap: ref.top10.filter(a => result.top10.some(b => a.tokenId === b.tokenId)).length,
        referenceMargin: ref.top10[0].value - ref.top10[1].value,
    };
}

const qualityPrompts = [
    { id: "ja-dialogue", prompt: "あなたは気の利く友人です。最近忙しくて趣味の時間が取れないという相談に、自然な日本語で短く返答してください。" },
    { id: "en-dialogue", prompt: "A friend says: I started learning piano, but I feel frustrated. Reply naturally in two short English sentences." },
    { id: "math", prompt: "17×23を計算してください。答えの数値だけを書いてください。", expected: "391" },
    { id: "logic", prompt: "All ravens are birds. No birds are mammals. Is a raven a mammal? Answer only YES or NO.", expected: "NO" },
    { id: "json", prompt: 'Output only a JSON object with keys "name" and "count". The name is "mio" and count is the integer 3.' },
    { id: "reasoning", prompt: "A train travels 60 km in 45 minutes. What is its average speed in km/h? Explain briefly.", thinking: true },
];
async function generateQuality(model, fixture, maxNewTokens) {
    model.resetCache();
    const ids = tokenizer.encodeChat([{ role: "user", content: fixture.prompt }], { addGenerationPrompt: true, enableThinking: Boolean(fixture.thinking) }).ids;
    const stop = tokenizer.stopTokenIds();
    const generatedIds = [];
    const decodeMs = [];
    let t = performance.now();
    let result = await model.greedy(ids, 0);
    const prefillMs = performance.now() - t;
    let next = result.nextTokenId;
    while (generatedIds.length < maxNewTokens && !stop.has(next)) {
        generatedIds.push(next);
        if (generatedIds.length >= maxNewTokens || ids.length + generatedIds.length > model.maxSeq) break;
        t = performance.now();
        result = await model.greedy([next], ids.length + generatedIds.length - 1);
        decodeMs.push(performance.now() - t);
        next = result.nextTokenId;
    }
    const text = tokenizer.decode(generatedIds, { skipSpecialTokens: true });
    let automaticCheck = null;
    if (fixture.expected) automaticCheck = text.trim() === fixture.expected;
    if (fixture.id === "json") {
        try {
            const object = JSON.parse(text);
            automaticCheck = object.name === "mio" && object.count === 3;
        } catch { automaticCheck = false; }
    }
    const time = decodeMs.reduce((s, x) => s + x, 0);
    return {
        ...fixture, promptTokens: ids.length, generatedIds, text,
        raw: tokenizer.decode(generatedIds, { skipSpecialTokens: false }),
        ended: stop.has(next) ? "stopToken" : generatedIds.length >= maxNewTokens ? "maxNewTokens" : "capacity",
        automaticCheck, prefillMs, decodeMs, decodeTokensPerSecond: time ? 1000 * decodeMs.length / time : null,
    };
}

$("kernel").onclick = async () => {
    if (busy) return;
    start("kernels");
    try {
        for (const mode of ["reference", "mixed", "aggressive"]) {
            const target = report.modes[mode] = { status: "running", tests: [] };
            let device;
            try {
                const activationDtype = mode === "reference" ? "fp32" : "fp16";
                checkpoint(mode + ": requesting device");
                device = await requestDevice(activationDtype === "fp16", target);
                await runKernelTests(device, mode === "aggressive" ? "fp16" : "fp32", result => {
                    target.tests.push(result);
                    checkpoint(`${mode}: ${result.pass ? "PASS" : "FAIL"} ${result.name}`);
                }, activationDtype);
                target.status = target.gpuErrors?.length || target.tests.some(t => !t.pass) ? "failed" : "complete";
            } catch (error) {
                target.error = String(error.stack || error);
                target.status = "failed";
                checkpoint(target.error);
            } finally { device?.destroy(); checkpoint(); }
        }
    } catch (error) { report.errors.push(String(error.stack || error)); }
    finally { finish(); }
};

$("compare").onclick = async () => {
    if (busy) return;
    const settings = {
        source: $("source").value,
        remote: $("remote").value.trim(),
        modes: Array.from(document.querySelectorAll('input[name="mode"]:checked'), x => x.value),
        context: Number($("context").value), forced: Number($("forced").value),
        newTokens: Number($("new-tokens").value), quality: $("quality").checked,
        diagnostic: $("diagnostic").checked,
    };
    if (!settings.modes.length || !Number.isInteger(settings.context) || settings.context < 8 || settings.context > 1024 || !Number.isInteger(settings.forced) || settings.forced < 1 || settings.forced > 128 || !Number.isInteger(settings.newTokens) || settings.newTokens < 8 || settings.newTokens > 512) {
        $("status").textContent = "Select modes and valid token limits.";
        return;
    }
    const files = { core: $("core").files[0], ple: Array.from($("ple").files) };
    start("model", settings);
    const references = [];
    const refQuality = new Map();
    try {
        if (settings.quality || settings.diagnostic) tokenizer ??= await Gemma4Tokenizer.fromDirectory("../../tokenizer/gemma4");
        const pattern = [2364, 155122, 12705, 20124, 528, 886, 13315, 236761, 107];
        const promptIds = [2, ...Array.from({ length: settings.context - 1 }, (_, i) => pattern[i % pattern.length])];
        const forcedIds = Array.from({ length: settings.forced }, (_, i) => pattern[i % pattern.length]);
        report.fixture = { promptIds, forcedIds };
        const old = historicalF2.fixture;
        const historyComparable = promptIds.length === old.promptIds.length
            && promptIds.every((v, i) => v === old.promptIds[i])
            && old.forcedIds.every((v, i) => forcedIds[i] === v);
        report.historicalF2 = { sourceReport: historicalF2.sourceReport, fixtureMatches: historyComparable,
            note: "Same model distribution/weights must be selected. Historical full logits and hashes were not saved." };
        const capacity = Math.max(settings.context + settings.forced, settings.newTokens + 128, 640);
        for (const mode of settings.modes) {
            const isNative = mode !== "reference";
            const target = report.modes[mode] = { status: "running", steps: [], quality: [], diagnostics: [] };
            let device;
            let model;
            let inventory;
            try {
                checkpoint(mode + ": requesting device");
                device = await requestDevice(isNative, target);
                inventory = trackBuffers(device);
                const precision = presets[mode === "reference" ? "original" : mode];
                const selected = await selectRuntime(precision);
                target.precision = precision;
                const reader = await getReader(selected.runtime, settings, files);
                const { accumulation, attentionAccumulation, kvCacheDtype } = precision;
                {
                    const compiled = await native.validateShaders(device, accumulation, attentionAccumulation, kvCacheDtype, precision.activationDtype);
                    const errors = compiled.flatMap(x => x.messages.filter(m => m.type === "error"));
                    if (errors.length) throw new Error(JSON.stringify(errors));
                }
                const Constructor = selected.Gemma4WebGPU;
                model = new Constructor(device, reader, {
                    maxSeq: capacity, lmChunkRows: 4096, ...precision,
                    log: message => { if (/Layer |preload|diag/.test(message)) log(message); },
                });
                checkpoint(mode + ": loading unchanged model weights");
                const startLoad = performance.now();
                await model.load();
                await device.queue.onSubmittedWorkDone();
                target.loadMs = performance.now() - startLoad;
                target.inventoryAfterLoad = inventory();
                target.cache = model.cacheSummary();
                if (!isNative) {
                    target.cache.allocatedBytes = model.caches.reduce((sum, c) => sum + (c ? c.k.size + c.v.size : 0), 0);
                    target.cache.dtype = "fp32";
                }
                checkpoint(mode + ": loaded");
                model.resetCache();
                for (let step = 0; step <= settings.forced; step++) {
                    checkpoint(`${mode}: ${step ? "forced decode " + step : "prefill"}`);
                    const t = performance.now();
                    const result = await model.greedy(step ? [forcedIds[step - 1]] : promptIds, step ? promptIds.length + step - 1 : 0);
                    const elapsedMs = performance.now() - t;
                    if (!isNative) references[step] = result;
                    const compare = references[step] ? metrics(references[step], result) : null;
                    const oldStep = historyComparable ? historicalF2.modes[mode]?.steps[step] : null;
                    const historical = oldStep ? {
                        argmaxMatch: result.nextTokenId === oldStep.nextTokenId,
                        top10Overlap: oldStep.top10.filter(x => result.top10.some(y => y.tokenId === x.tokenId)).length,
                        maxAbsOnOldTop10: Math.max(...oldStep.top10.map(x => Math.abs(result.logits[x.tokenId] - x.value))),
                    } : null;
                    target.steps.push({ step, elapsedMs, comparison: compare, historicalF2: historical,
                        nextTokenId: result.nextTokenId, top10: result.top10, cache: model.cacheSummary() });
                    checkpoint(`${mode}: step ${step} ${elapsedMs.toFixed(1)} ms, RMSE ${compare?.rmse ?? "not compared"}`);
                }
                target.inventoryAfterNumerical = inventory();
                if (settings.quality) {
                    for (const fixture of qualityPrompts) {
                        checkpoint(`${mode}: quality ${fixture.id}`);
                        const result = await generateQuality(model, fixture, settings.newTokens);
                        if (!isNative) refQuality.set(fixture.id, result.generatedIds);
                        const baseline = refQuality.get(fixture.id);
                        result.exactIdsMatch = baseline ? baseline.length === result.generatedIds.length && baseline.every((v, i) => v === result.generatedIds[i]) : null;
                        const oldQuality = historicalF2.modes[mode]?.quality.find(x => x.id === fixture.id && x.prompt === fixture.prompt);
                        if (oldQuality) {
                            const count = Math.min(oldQuality.generatedIds.length, result.generatedIds.length);
                            const prefixMatches = oldQuality.generatedIds.slice(0, count).every((v, i) => v === result.generatedIds[i]);
                            result.historicalF2 = {
                                comparedTokens: count,
                                prefixMatches,
                                previousEnded: oldQuality.ended,
                                previousTokens: oldQuality.generatedIds.length,
                                exactIdsMatch: oldQuality.ended === "stopToken" ? prefixMatches && oldQuality.generatedIds.length === result.generatedIds.length : null,
                            };
                        }
                        target.quality.push(result);
                        checkpoint(`${mode}: ${fixture.id} — ${result.text.slice(0, 200)}`);
                    }
                }
                target.inventoryAfterTimedWork = inventory();
                if (settings.diagnostic && isNative) {
                    checkpoint(mode + ": untimed detailed diagnostics");
                    model.resetCache();
                    await model.greedy(promptIds.slice(0, 8), 0, {
                        diagnostic: true,
                        onDiagnostic: record => {
                            target.diagnostics.push(record);
                            // Persist per-stage progress to recover the last finite stage after a crash.
                            checkpoint();
                        },
                    });
                    target.diagnosticComplete = true;
                }
                target.status = target.gpuErrors?.length || target.deviceLost ? "failed" : "complete";
            } catch (error) {
                target.error = String(error.stack || error);
                target.status = "failed";
                checkpoint(target.error);
            } finally {
                if (inventory) target.inventoryBeforeDispose = inventory();
                try { model?.dispose(); } catch (error) { target.disposeError = String(error); target.status = "failed"; }
                if (inventory) target.inventoryAfterDispose = inventory();
                device?.destroy();
                model = null;
                checkpoint(mode + ": " + target.status);
            }
        }
    } catch (error) { report.errors.push(String(error.stack || error)); }
    finally { finish(); }
};

$("save").onclick = () => {
    if (!report) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `gemma4-native-fp16-${report.kind}-${Date.now()}.json`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
};
$("recover").onclick = () => {
    if (busy) return;
    try {
        const previous = localStorage.getItem(STORAGE_KEY);
        if (!previous) throw new Error("No partial report found");
        report = JSON.parse(previous);
        $("status").textContent = `Recovered ${report.kind}: ${report.status}`;
        $("trace").textContent = JSON.stringify(report.progress, null, 2);
        $("save").disabled = false;
    } catch (error) { $("status").textContent = error.message; }
};
function syncSource() {
    const local = $("source").value === "local";
    $("core-field").hidden = !local;
    $("ple-field").hidden = !local;
    $("remote-field").hidden = $("source").value !== "remote";
}
$("source").onchange = syncSource;
syncSource();


// Separate benchmark: no engine edits and no diagnostics in the timed loop.
function auditStats(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    return {
        meanMs: mean,
        medianMs: (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.ceil((sorted.length - 1) / 2)]) / 2,
        p90Ms: sorted[Math.ceil(sorted.length * 0.9) - 1],
        tokensPerSecond: 1000 / mean,
    };
}

function auditFrame() {
    if (document.visibilityState !== "visible") throw new Error("Keep this tab visible during the audit");
    return new Promise((resolve, reject) => {
        const timeout = setTimeout(() => {
            cancelAnimationFrame(id);
            reject(new Error("Animation frame timeout: keep the tab visible"));
        }, 3000);
        const id = requestAnimationFrame(() => {
            clearTimeout(timeout);
            resolve();
        });
    });
}

$("audit").onclick = async () => {
    if (busy) return;
    const context = Number($("audit-context").value);
    const tokens = Number($("audit-tokens").value);
    if (!Number.isInteger(context) || context < 8 || context > 1024 || !Number.isInteger(tokens) || tokens < 8 || tokens > 128) {
        $("status").textContent = "Invalid audit token limits";
        return;
    }
    const order = $("audit-order").value === "mixed-first" ? ["mixed", "reference"] : ["reference", "mixed"];
    const settings = {
        source: $("source").value,
        remote: $("remote").value.trim(),
        modes: order,
        context,
        tokens,
        warmup: 4,
        blocks: 2,
        maxSeq: Math.max(512, context + tokens + 4),
        lmChunkRows: 4096,
    };
    const files = { core: $("core").files[0], ple: Array.from($("ple").files) };
    const pattern = [2364, 155122, 12705, 20124, 528, 886, 13315, 236761, 107];
    const prompt = [2, ...Array.from({ length: context - 1 }, (_, i) => pattern[i % pattern.length])];
    const forced = Array.from({ length: tokens + settings.warmup }, (_, i) => pattern[i % pattern.length]);
    const conditions = [
        { id: "A", track: false, pace: false },
        { id: "B", track: true, pace: false },
        { id: "C", track: false, pace: true },
        { id: "D", track: true, pace: true },
    ];
    start("decode-audit", settings);
    report.fixture = { prompt, forced, conditions };
    try {
        for (const mode of order) {
            const target = report.modes[mode] = { status: "running", runs: [], phases: [] };
            const isNative = mode === "mixed";
            let device;
            let model;
            try {
                checkpoint(mode + ": loading audit model");
                device = await requestDevice(isNative, target);
                const reader = await getReader(native, settings, files);
                model = new Native(device, reader, {
                    ...(isNative ? presets.mixed : presets.original),
                    maxSeq: settings.maxSeq,
                    lmChunkRows: settings.lmChunkRows,
                    accumulation: "fp32",
                    log: () => {},
                });
                await model.load();
                await device.queue.onSubmittedWorkDone();
                const originalCreate = device.createBuffer;
                for (let block = 0; block < settings.blocks; block++) {
                    const sequence = block === 0 ? conditions : [...conditions].reverse();
                    for (const condition of sequence) {
                        checkpoint(`${mode}: block ${block + 1}, condition ${condition.id}`);
                        let inventory = null;
                        if (condition.track) inventory = trackBuffers(device);
                        const timings = [];
                        const waits = [];
                        const predicted = [];
                        try {
                            model.resetCache();
                            await model.greedy(prompt, 0);
                            for (let i = 0; i < forced.length; i++) {
                                if (document.visibilityState !== "visible") throw new Error("Keep the audit tab visible");
                                const waitStart = performance.now();
                                if (condition.pace) await auditFrame();
                                const begin = performance.now();
                                const result = await model.greedy([forced[i]], context + i);
                                const end = performance.now();
                                if (i >= settings.warmup) {
                                    timings.push(end - begin);
                                    waits.push(begin - waitStart);
                                    predicted.push(result.nextTokenId);
                                }
                            }
                            const measured = auditStats(timings);
                            const wall = auditStats(timings.map((x, i) => x + waits[i]));
                            target.runs.push({ block: block + 1, ...condition, ...measured, wallTokensPerSecond: wall.tokensPerSecond, timings, waits, predicted, inventory: inventory?.() ?? null });
                            checkpoint(`${mode}: ${condition.id} ${measured.meanMs.toFixed(2)} ms/token (wall ${wall.tokensPerSecond.toFixed(2)} tok/s)`);
                        } finally {
                            if (condition.track) device.createBuffer = originalCreate;
                        }
                    }
                }
                // Synchronizing after forward changes scheduling; these numbers are not the ordinary decode timings.
                checkpoint(mode + ": separate synchronized phase measurements");
                model.resetCache();
                await model.greedy(prompt, 0);
                for (let i = 0; i < settings.warmup + 8; i++) {
                    const t0 = performance.now();
                    const hidden = await model.forward([forced[i]], context + i);
                    let logits;
                    try {
                        await device.queue.onSubmittedWorkDone();
                        const t1 = performance.now();
                        logits = await model.logits(hidden);
                        const t2 = performance.now();
                        // Equivalent scan for finiteness and top-10 is timed separately with the same algorithm for both modes.
                        const top = [];
                        let finite = 0;
                        for (let j = 0; j < logits.length; j++) {
                            const value = logits[j];
                            if (Number.isFinite(value)) finite++;
                            if (top.length < 10 || value > top[top.length - 1].value) {
                                top.push({ tokenId: j, value });
                                top.sort((a, b) => b.value - a.value);
                                if (top.length > 10) top.pop();
                            }
                        }
                        if (finite !== logits.length) throw new Error("Non-finite logits in phase audit");
                        const t3 = performance.now();
                        if (i >= settings.warmup) target.phases.push({ forwardMs: t1 - t0, headReadbackMs: t2 - t1, cpuScanMs: t3 - t2, nextTokenId: top[0].tokenId });
                    } finally {
                        hidden.destroy();
                    }
                }
                target.status = target.gpuErrors?.length || target.deviceLost ? "failed" : "complete";
            } catch (error) {
                target.error = String(error.stack || error);
                target.status = "failed";
                checkpoint(target.error);
            } finally {
                try { model?.dispose(); } catch (error) { target.disposeError = String(error); target.status = "failed"; }
                device?.destroy();
                checkpoint(mode + ": " + target.status);
            }
        }
    } catch (error) {
        report.errors.push(String(error.stack || error));
    } finally {
        finish();
    }
};
