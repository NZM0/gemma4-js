import { Gemma4WebGPU as Baseline } from "./regression-phase2-engine.js";
import { Gemma4WebGPU as Candidate } from "./gemma4-webgpu.js?v=cache-state-b1";
import { applyPrefillProfile as baselineProfile } from "./regression-phase2-profile.js";
import { applyPrefillProfile as candidateProfile } from "./prefill-profile.js?v=cache-state-b1";
import { CorePlusW4PleShardReader } from "./gpu-runtime.js?v=turbo-prefill-v2";
import { TurboHeadReader } from "./head-reader.js?v=turbo-phase3d-vector";
import { loadBundled } from "./bundled-loader.js?v=turbo-prefill-v2";
import { compare, fixture } from "./phase3e-metrics.mjs";

const $ = id => document.getElementById(id);
const tokens = [2, ...fixture([2364, 155122, 12705, 20124, 528, 886, 13315, 236761, 107], 482)];
const continuation = fixture([107, 2364, 155122, 12705, 20124, 528, 886, 13315, 236761], 16);
const settings = {block: 32, fence: 5, grouping: 0};
const storageKey = "gemma4-ordinary-regression-c-final-1";
let report = null;
let busy = false;

function log(message) {
    $("log").textContent += message + "\n";
}

function persist() {
    try { localStorage.setItem(storageKey, JSON.stringify(report)); } catch (_) {}
}

function check(id, condition, details = {}) {
    report.tests.push({id, status: condition ? "PASS" : "FAIL", details});
    log(`${condition ? "PASS" : "FAIL"} ${id}: ${JSON.stringify(details)}`);
    persist();
}

function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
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

async function modelFiles(bits, source) {
    if (source === "bundled") return loadBundled(bits);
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
    let created = 0, destroyed = 0, bytes = 0, peakBytes = 0;
    device.createBuffer = descriptor => {
        const buffer = create(descriptor);
        const destroy = buffer.destroy.bind(buffer);
        live.set(buffer, buffer.size);
        created++;
        bytes += buffer.size;
        peakBytes = Math.max(peakBytes, bytes);
        buffer.destroy = () => {
            if (live.has(buffer)) {
                destroyed++;
                bytes -= live.get(buffer);
                live.delete(buffer);
            }
            return destroy();
        };
        return buffer;
    };
    return () => ({created, destroyed, live: live.size, bytes, peakBytes});
}

async function timedGreedy(model, ids, position, compact) {
    const start = performance.now();
    const out = await model.greedy(ids, position, {compact});
    return {out, elapsedMs: performance.now() - start};
}

async function runEngine(adapter, name, config, references) {
    const Engine = name === "baseline" ? Baseline : Candidate;
    const apply = name === "baseline" ? baselineProfile : candidateProfile;
    const entry = {runs: [], errors: []};
    report.engines[name] = entry;
    let model, device, scopes = 0, summary;
    let intentionallyDestroyed = false;
    try {
        device = await adapter.requestDevice();
        device.lost.then(info => {
            if (!intentionallyDestroyed) {
                entry.errors.push("Device lost: " + info.message);
                report.passed = false;
                persist();
            }
        });
        device.addEventListener("uncapturederror", e => entry.errors.push(e.error.message));
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        scopes = 2;
        summary = trackBuffers(device);
        log("Loading " + name + " (only one engine resident)");
        const {reader, headReader} = await modelFiles(config.bits, config.source);
        model = new Engine(device, reader, {maxSeq: 4096, headReader, log});
        await model.load();
        await apply(model, config.profile, settings);
        entry.profile = model.prefillProfile;
        await device.queue.onSubmittedWorkDone();
        // Time only the shared input preparation API, without enabling dispatch profiling.
        const originalInput = model.inputBuffers.bind(model);
        let inputMs = 0;
        model.inputBuffers = async (...args) => {
            const start = performance.now();
            try { return await originalInput(...args); }
            finally { inputMs += performance.now() - start; }
        };
        // Compile both prefill and decode paths before timing.
        model.resetCache();
        const warm = await model.greedy(tokens.slice(0, 32), 0, {compact: false});
        const warmDecode = await model.greedy([tokens[32]], 32, {compact: true});
        await device.queue.onSubmittedWorkDone();
        const vectors = {warm: warm.logits, final: []};
        entry.warmDecodeId = warmDecode.nextTokenId;
        for (let trial = 0; trial < config.repeats; trial++) {
            model.resetCache();
            inputMs = 0;
            const first = await timedGreedy(model, tokens, 0, true);
            const run = {prefillMs: first.elapsedMs, prefillTiming: first.out.timing, prefillInputMs: inputMs, prefillNonInputMs: first.elapsedMs - inputMs, firstId: first.out.nextTokenId, decodeMs: [], decodeIds: []};
            // Teacher-forced identical input IDs isolate speed from differing sampled text.
            inputMs = 0;
            for (let i = 0; i < continuation.length; i++) {
                const step = await timedGreedy(model, [continuation[i]], tokens.length + i, true);
                run.decodeMs.push(step.elapsedMs);
                run.decodeIds.push(step.out.nextTokenId);
            }
            run.decodeInputMs = inputMs;
            run.decodeTotalMs = run.decodeMs.reduce((a, b) => a + b, 0);
            run.decodeTokensPerSecond = continuation.length * 1000 / run.decodeTotalMs;
            const last = await model.greedy([107], tokens.length + continuation.length, {compact: false});
            vectors.final.push(last.logits);
            run.finalId = last.nextTokenId;
            run.cache = model.cacheSummary();
            run.scratch = model.ops.scratch.summary();
            if (name === "candidate") run.inventory = model.stateSummary();
            entry.runs.push(run);
            check(name + " ordinary cache / scratch " + trial, run.cache.caches === 15 && run.scratch.live === 0 && (!run.inventory || (run.inventory.states === 1 && run.inventory.snapshots === 0)), {cache: run.cache, scratch: run.scratch, inventory: run.inventory});
            log(`${name} trial ${trial + 1}: ${run.prefillMs.toFixed(1)} ms prefill, ${run.decodeTokensPerSecond.toFixed(2)} tokens/s decode`);
            persist();
        }
        references[name] = vectors;
        model.dispose();
        model = null;
        await device.queue.onSubmittedWorkDone();
        entry.buffers = summary();
        check(name + " buffer disposal", entry.buffers.live === 0 && entry.buffers.bytes === 0, entry.buffers);
        const validation = await device.popErrorScope();
        scopes--;
        const oom = await device.popErrorScope();
        scopes--;
        check(name + " GPU errors", !validation && !oom && !entry.errors.length, {validation: validation?.message ?? null, oom: oom?.message ?? null, errors: entry.errors});
    } finally {
        try { model?.dispose(); } catch (error) { entry.errors.push(String(error)); }
        while (scopes > 0) {
            scopes--;
            try { const error = await device.popErrorScope(); if (error) entry.errors.push(error.message); } catch (error) { entry.errors.push(String(error)); }
        }
        intentionallyDestroyed = true;
        device?.destroy();
        persist();
    }
}

async function run() {
    if (busy) return;
    busy = true;
    $("run").disabled = true;
    $("log").textContent = "";
    const config = {profile: $("profile").value, bits: Number($("bits").value), source: $("source").value, repeats: Number($("repeats").value), order: $("order").value};
    report = {version: "ordinary-regression-c-final-1", baselineCommit: "f6c1260dce97907e8cf282e3dc2d72884d3f92c2", userAgent: navigator.userAgent, config, settings, tokens, continuation, engines: {}, tests: [], completed: false, passed: false};
    persist();
    try {
        const references = {};
        const order = config.order === "baseline" ? ["baseline", "candidate"] : ["candidate", "baseline"];
        for (const name of order) {
            // Request a fresh adapter as requestDevice can consume an adapter.
            const adapter = await navigator.gpu?.requestAdapter({powerPreference: "high-performance"});
            if (!adapter) throw new Error("No WebGPU adapter");
            await runEngine(adapter, name, config, references);
        }
        const a = report.engines.baseline;
        const b = report.engines.candidate;
        check("same profile settings", JSON.stringify(a.profile) === JSON.stringify(b.profile), {baseline: a.profile, candidate: b.profile});
        const warm = compare(references.baseline.warm, references.candidate.warm);
        check("warm full logits exact", warm.maxAbs === 0, warm);
        check("warm compact decode ID", a.warmDecodeId === b.warmDecodeId);
        for (let i = 0; i < config.repeats; i++) {
            const metrics = compare(references.baseline.final[i], references.candidate.final[i]);
            check("final full logits exact " + i, metrics.maxAbs === 0, metrics);
            check("compact prefill and decode IDs " + i, a.runs[i].firstId === b.runs[i].firstId && JSON.stringify(a.runs[i].decodeIds) === JSON.stringify(b.runs[i].decodeIds));
        }
        const baselinePrefill = median(a.runs.map(r => r.prefillMs));
        const candidatePrefill = median(b.runs.map(r => r.prefillMs));
        const baselineDecode = median(a.runs.map(r => r.decodeTotalMs));
        const candidateDecode = median(b.runs.map(r => r.decodeTotalMs));
        const baselineNonInput = median(a.runs.map(r => r.prefillNonInputMs));
        const candidateNonInput = median(b.runs.map(r => r.prefillNonInputMs));
        const prefillRatio = candidatePrefill / baselinePrefill;
        const decodeRatio = candidateDecode / baselineDecode;
        report.performance = {baselinePrefill, candidatePrefill, baselineNonInput, candidateNonInput, nonInputRatio: candidateNonInput / baselineNonInput, baselineDecode, candidateDecode, prefillRatio, decodeRatio, threshold: 1.10, verdict: prefillRatio > 1.10 || decodeRatio > 1.10 ? "REVIEW" : "NO_LARGE_REGRESSION_OBSERVED"};
        log("Performance: " + JSON.stringify(report.performance));
        report.completed = true;
        report.passed = report.tests.every(t => t.status === "PASS") && Object.values(report.engines).every(e => !e.errors.length);
    } catch (error) {
        report.error = String(error.stack || error);
        log(report.error);
    } finally {
        persist();
        log(`Completed: ${report.completed}; correctness passed: ${report.passed}; performance: ${report.performance?.verdict ?? "NOT_MEASURED"}`);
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
    a.download = "gemma4-ordinary-regression-report.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
