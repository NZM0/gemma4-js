import { Gemma4WebGPU } from "./gemma4-webgpu.js?v=turbo-prefill-v2";
import { CorePlusW4PleShardReader, GPUProfiler, setExecutionTest, newExecutionStats } from "./gpu-runtime.js?v=turbo-prefill-v2";
import { TurboHeadReader } from "./head-reader.js?v=turbo-phase3d-vector";
import { loadBundled } from "./bundled-loader.js?v=turbo-prefill-v2";
import { applyPrefillProfile, tunePrefillProfile } from "./prefill-profile.js?v=turbo-prefill-v2";
import { compare, parity, fixture } from "./phase3e-metrics.mjs";

const $ = id => document.getElementById(id);
const sequence = [2, ...fixture([2364, 155122, 12705, 20124, 528, 886, 13315, 236761, 107], 639)];
const boundaries = [483, 511, 512, 513, 638, 639, 640];
const storageKey = "gemma4-prefill-release-report-v2";
let report = null;
let busy = false;

function log(message) {
    $("log").textContent += message + "\n";
}

function persist() {
    try { localStorage.setItem(storageKey, JSON.stringify(report)); } catch (_) {}
}

function record(id, status, details = {}) {
    report.tests.push({id, status, details});
    log(status + " " + id + ": " + JSON.stringify(details));
    persist();
}

function check(id, condition, details = {}) {
    record(id, condition ? "PASS" : "FAIL", details);
    if (!condition) throw new Error("Validation failed: " + id);
}

async function filesFor(input, format) {
    const files = Array.from($(input).files);
    for (const file of files.filter(f => f.name === "manifest.json")) {
        const manifest = JSON.parse(await file.text());
        if (manifest.format !== format) continue;
        const root = file.webkitRelativePath.slice(0, -file.name.length);
        const relevant = files.filter(f => f.webkitRelativePath.startsWith(root));
        return {manifest, file, files: relevant, map: new Map(relevant.map(f => [f.webkitRelativePath.slice(root.length), f]))};
    }
    throw new Error("Missing manifest: " + format);
}

async function modelFiles(bits) {
    if ($("source").value === "bundled") return loadBundled(bits);
    const ple = await filesFor("ple", "gemma4-ple-w4-sharded-v1");
    const dist = bits ? await filesFor("turbo", "gemma4-turbo-head-v1") : null;
    const core = bits ? dist.map.get(dist.manifest.core) : $("core").files[0];
    if (!core || !ple.manifest.complete) throw new Error("Incomplete distribution");
    return {
        reader: await CorePlusW4PleShardReader.fromFiles(core, ple.file, ple.files.filter(f => f.name.endsWith(".bin"))),
        headReader: bits ? new TurboHeadReader(dist.manifest, dist.map, bits) : null
    };
}

function trackBuffers(device) {
    const create = device.createBuffer.bind(device);
    const live = new Map();
    let created = 0;
    let destroyed = 0;
    device.createBuffer = descriptor => {
        const buffer = create(descriptor);
        const destroy = buffer.destroy.bind(buffer);
        live.set(buffer, {size: buffer.size, label: buffer.label});
        created++;
        buffer.destroy = () => {
            if (live.delete(buffer)) destroyed++;
            return destroy();
        };
        return buffer;
    };
    return () => ({created, destroyed, live: live.size, bytes: [...live.values()].reduce((a, b) => a + b.size, 0), remaining: [...live.values()].slice(0, 10)});
}

function checkCache(model, position, name) {
    const active = model.caches.filter(Boolean);
    const valid = active.length === 15 && active.every(c => c.length === position && (c.sliding ? c.capacity === 639 : position > 512 ? c.capacity === 1024 : [512, 1024].includes(c.capacity)));
    check(name + " KV @" + position, valid, model.cacheSummary());
    check(name + " shared KV @" + position, model.shared.sliding === model.caches[13] && model.shared.full === model.caches[14] && model.caches.slice(15).every(c => c === null));
    check(name + " scratch @" + position, model.ops.scratch.summary().live === 0, model.ops.scratch.summary());
}

async function evaluate(model, ids, position, instrument = false) {
    const stats = instrument ? newExecutionStats(0) : null;
    let hidden;
    try {
        if (stats) {
            setExecutionTest(model.device, stats);
            model.executionStats = stats;
        }
        const start = performance.now();
        hidden = await model.forward(ids, position);
        await model.device.queue.onSubmittedWorkDone();
        const forwardMs = performance.now() - start;
        if (stats) {
            setExecutionTest(model.device, null);
            model.executionStats = null;
        }
        const headStart = performance.now();
        const logits = await model.logits(hidden);
        const headMs = performance.now() - headStart;
        const compact = await model.compactLogits(hidden);
        let best = 0;
        for (let i = 0; i < logits.length; i++) {
            if (!Number.isFinite(logits[i])) throw new Error("Nonfinite logit");
            if (logits[i] > logits[best]) best = i;
        }
        if (compact.nextTokenId !== best || Math.abs(compact.value - logits[best]) > 0.001) {
            throw new Error("Compact argmax mismatch");
        }
        return {logits, forwardMs, headMs, inputMs: stats?.inputMs ?? null, compact: compact.nextTokenId};
    } finally {
        hidden?.destroy();
        if (stats) {
            setExecutionTest(model.device, null);
            model.executionStats = null;
        }
    }
}

async function runSuite(device, model, optimized) {
    const references = new Map();
    const results = {};
    const settings = {block: 32, fence: 5, grouping: 0};
    for (const name of ["legacy", optimized]) {
        const config = await applyPrefillProfile(model, name, settings);
        record(name + " config", "INFO", config);
        model.resetCache();
        // Warm the selected path before measuring; no second long prefill.
        const warm = await model.forward(sequence.slice(0, 32), 0);
        await device.queue.onSubmittedWorkDone();
        warm.destroy();
        model.resetCache();
        const tokens = [];
        let position = 0;
        let next;
        for (const end of boundaries) {
            record(name + " begin @" + end, "INFO");
            const out = await evaluate(model, sequence.slice(position, end), position, end === 483);
            if (end === 483) {
                const timing = {forwardMs: out.forwardMs, inputMs: out.inputMs, nonInputMs: out.forwardMs - out.inputMs, headMs: out.headMs};
                results[name] = timing;
                record(name + " 483-token timing", "MEASURED", timing);
            }
            if (name === "legacy") references.set(end, out.logits);
            else {
                const metrics = compare(references.get(end), out.logits);
                check(name + " logits @" + end, parity(metrics), metrics);
            }
            position = end;
            next = out.compact;
            checkCache(model, position, name);
        }
        // Use the legacy-generated continuation as a common fixed input for numerical comparisons.
        // Also verify that the actual greedy choice remains the same at every step.
        for (let step = 0; step < 8; step++) {
            tokens.push(next);
            const expected = references.get("token-" + step);
            if (name === "legacy") references.set("token-" + step, next);
            else check(name + " greedy token " + step, next === expected, {actual: next, expected});
            const out = await evaluate(model, [next], position++);
            if (name === "legacy") references.set("decode-" + step, out.logits);
            else {
                const metrics = compare(references.get("decode-" + step), out.logits);
                check(name + " decode logits " + step, parity(metrics), metrics);
            }
            next = out.compact;
        }
        record(name + " generated IDs", "INFO", tokens);
        checkCache(model, position, name);
        model.resetCache();
        check(name + " reset lengths", model.caches.filter(Boolean).every(c => c.length === 0) && Object.keys(model.shared).length === 0);
        const short = await evaluate(model, sequence.slice(0, 32), 0);
        model.resetCache();
        const again = await evaluate(model, sequence.slice(0, 32), 0);
        const resetMetrics = compare(short.logits, again.logits);
        check(name + " reset/replay", resetMetrics.maxAbs === 0, resetMetrics);
        model.resetCache();
    }
    const speed = results.legacy.forwardMs / results[optimized].forwardMs;
    const computeProxy = results.legacy.nonInputMs / results[optimized].nonInputMs;
    record("performance comparison", "MEASURED", {results, speedup: speed, nonInputSpeedup: computeProxy});

    // Real public configuration path with optional grouped passes, checked on a short block.
    const plain = await evaluate(model, sequence.slice(0, 32), 0);
    model.resetCache();
    await applyPrefillProfile(model, optimized, {...settings, grouping: 4});
    const grouped = await evaluate(model, sequence.slice(0, 32), 0);
    const groupMetrics = compare(plain.logits, grouped.logits);
    check("public grouping toggle", groupMetrics.maxAbs === 0, groupMetrics);
    model.resetCache();
    await applyPrefillProfile(model, optimized, settings);

    if (device.features.has("timestamp-query")) {
        const profiler = new GPUProfiler(device);
        let hidden;
        try {
            profiler.start();
            hidden = await model.forward(sequence.slice(0, 32), 0);
            const profile = await profiler.collect();
            check("separate GPU timestamp phases", profile.forwardBlocks.length === 1 && profile.forwardBlocks[0].position === 0, profile);
        } finally {
            hidden?.destroy();
            profiler.dispose();
        }
        model.resetCache();
    } else record("GPU timestamp phases", "SKIP", {reason: "timestamp-query unsupported"});

    if ($("auto").checked) {
        const tuned = await tunePrefillProfile(model, sequence, log);
        const out = await evaluate(model, sequence.slice(0, 32), 0);
        const metrics = compare(plain.logits, out.logits);
        check("Auto selection + logits", parity(metrics), {tuned, metrics});
        model.resetCache();
    } else record("Auto live tuning", "SKIP", {reason: "optional extra trials"});
}

async function run() {
    if (busy) return;
    busy = true;
    $("run").disabled = true;
    $("log").textContent = "";
    const optimized = $("profile").value;
    const bits = Number($("bits").value);
    report = {version: "prefill-release-v2", userAgent: navigator.userAgent, profile: optimized, bits, source: $("source").value, fixture: sequence, tests: [], completed: false, passed: false};
    let device, model, scope = false, summary;
    const gpuErrors = [];
    try {
        const adapter = await navigator.gpu?.requestAdapter({powerPreference: "high-performance"});
        if (!adapter) throw new Error("No WebGPU adapter");
        const timestamp = adapter.features.has("timestamp-query");
        device = await adapter.requestDevice({requiredFeatures: timestamp ? ["timestamp-query"] : []});
        device.lost.then(info => { if (info.reason !== "destroyed") { gpuErrors.push(info.message); record("device lost", "FAIL", info.message); report.passed = false; persist(); } });
        device.addEventListener("uncapturederror", e => gpuErrors.push(e.error.message));
        device.pushErrorScope("validation");
        scope = true;
        summary = trackBuffers(device);
        record("device", "INFO", {timestamp, workgroupMemory: device.limits.maxComputeWorkgroupStorageSize});
        const {reader, headReader} = await modelFiles(bits);
        model = new Gemma4WebGPU(device, reader, {maxSeq: 1024, headReader, log});
        await model.load();
        await device.queue.onSubmittedWorkDone();
        await runSuite(device, model, optimized);
        model.dispose();
        model = null;
        await device.queue.onSubmittedWorkDone();
        const balance = summary();
        check("buffer disposal balance", balance.live === 0, balance);
        const validation = await device.popErrorScope();
        scope = false;
        check("GPU validation", !validation && gpuErrors.length === 0, {validation: validation?.message ?? null, gpuErrors});
        report.completed = true;
        report.passed = true;
    } catch (error) {
        record("execution", "ERROR", String(error.stack || error));
    } finally {
        try { model?.dispose(); } catch (error) { record("dispose", "ERROR", String(error)); }
        if (scope) {
            try { const error = await device.popErrorScope(); if (error) record("GPU validation", "FAIL", error.message); } catch (error) { record("GPU scope", "ERROR", String(error)); }
        }
        device?.destroy();
        report.passed = report.completed && !report.tests.some(t => t.status === "FAIL" || t.status === "ERROR");
        persist();
        log("Completed: " + report.completed + "; passed: " + report.passed);
        busy = false;
        $("run").disabled = false;
    }
}

$("run").onclick = run;
$("save").onclick = () => {
    let data = report;
    if (!data) { try { data = JSON.parse(localStorage.getItem(storageKey)); } catch (_) {} }
    if (!data) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
    const a = document.createElement("a");
    a.href = url;
    a.download = "gemma4-prefill-release-report.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
