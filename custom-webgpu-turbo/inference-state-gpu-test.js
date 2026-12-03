import { Gemma4WebGPU, CacheBudgetError } from "./gemma4-webgpu.js?v=cache-state-b1";
import { CorePlusW4PleShardReader } from "./gpu-runtime.js?v=turbo-prefill-v2";
import { TurboHeadReader } from "./head-reader.js?v=turbo-phase3d-vector";
import { loadBundled } from "./bundled-loader.js?v=turbo-prefill-v2";
import { applyPrefillProfile } from "./prefill-profile.js?v=cache-state-b1";
import { compare, parity, fixture } from "./phase3e-metrics.mjs";

const $ = id => document.getElementById(id);
const sequence = [2, ...fixture([2364, 155122, 12705, 20124, 528, 886, 13315, 236761, 107], 1319)];
const boundaries = [511, 512, 513, 638, 639, 640];
const storageKey = "gemma4-inference-state-report-b1";
const settings = {block: 32, fence: 5, grouping: 0};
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
    let bytes = 0;
    let peakBytes = 0;
    device.createBuffer = descriptor => {
        const buffer = create(descriptor);
        const destroy = buffer.destroy.bind(buffer);
        live.set(buffer, {size: buffer.size, label: buffer.label});
        created++;
        bytes += buffer.size;
        peakBytes = Math.max(peakBytes, bytes);
        buffer.destroy = () => {
            if (live.delete(buffer)) {
                destroyed++;
                bytes -= buffer.size;
            }
            return destroy();
        };
        return buffer;
    };
    return () => ({created, destroyed, live: live.size, bytes, peakBytes, remaining: [...live.values()].slice(0, 10)});
}

function checkCache(model, expected, name) {
    const info = model.stateInfo();
    const active = model.caches.filter(Boolean);
    const valid = info.valid && info.position === expected.length &&
        info.tokenIds.every((id, i) => id === expected[i]) && active.length === 15 &&
        active.every(c => c.length === expected.length && c.oldest >= 0 && c.oldest <= c.length &&
            c.length - c.oldest <= c.capacity &&
            (c.sliding ? c.capacity === 639 && c.oldest <= Math.max(0, c.length - 512) : c.oldest === 0 && c.capacity >= c.length));
    check(name + " KV", valid, {position: info.position, allocatedBytes: info.allocatedBytes, retainedBytes: info.retainedBytes, local: info.layers[13], global: info.layers[14]});
    const shared = expected.length ? model.shared.sliding === model.caches[13] && model.shared.full === model.caches[14] : Object.keys(model.shared).length === 0;
    check(name + " shared KV", shared && model.caches.slice(15).every(c => c === null));
    check(name + " scratch", model.ops.scratch.summary().live === 0, model.ops.scratch.summary());
    return info;
}

function compareLogits(name, reference, actual, exact = false) {
    const metrics = compare(reference, actual);
    check(name, exact ? metrics.maxAbs === 0 : parity(metrics), metrics);
    return metrics;
}

function sameArray(a, b) {
    return a.length === b.length && a.every((v, i) => v === b[i]);
}

// Diagnostics only: read a few live K/V rows from *every* physical cache.
// The production state APIs never read KV buffers back to the CPU.
async function sampleKV(device, model) {
    const regions = [];
    let bytes = 0;
    for (const cache of model.caches.filter(Boolean)) {
        const stride = cache.headDim * 4;
        const positions = [...new Set([cache.oldest, Math.max(cache.oldest, cache.length - 512), cache.length - 1, 511, 512, 638, 639, 1277, 1278])]
            .filter(p => p >= cache.oldest && p < cache.length).sort((a, b) => a - b);
        for (const buffer of [cache.k, cache.v]) {
            for (const position of positions) {
                regions.push({buffer, offset: (position % cache.capacity) * stride, target: bytes, size: stride});
                bytes += stride;
            }
        }
    }
    if (!bytes) return new Uint32Array();
    const target = device.createBuffer({size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: "kv-test-sample"});
    let mapped = false;
    try {
        const encoder = device.createCommandEncoder();
        for (const r of regions) encoder.copyBufferToBuffer(r.buffer, r.offset, target, r.target, r.size);
        device.queue.submit([encoder.finish()]);
        await target.mapAsync(GPUMapMode.READ);
        mapped = true;
        return new Uint32Array(target.getMappedRange().slice(0));
    } finally {
        if (mapped) target.unmap();
        target.destroy();
    }
}

async function timedGreedy(model, ids, position) {
    const start = performance.now();
    const out = await model.greedy(ids, position);
    // Both full and cached greedy calls finish by reading back logits.
    return {out, elapsedMs: performance.now() - start};
}

async function rejectExpected(name, fn, predicate) {
    let error;
    try { await fn(); } catch (e) { error = e; }
    check(name, Boolean(error && predicate(error)), {error: error ? String(error) : null});
}

async function checkpoint(device, model, position) {
    const before = checkCache(model, sequence.slice(0, position), "before checkpoint @" + position);
    const sample = await sampleKV(device, model);
    const saved = await model.saveCache();
    record("save @" + position, "MEASURED", {elapsedMs: saved.elapsedMs, copiedBytes: saved.copiedBytes, inventory: model.stateSummary()});
    check("save retained range @" + position, saved.copiedBytes === before.retainedBytes);
    const next = sequence[position];
    // Advance past the boundary once, then restore and repeat the same operation.
    // This includes Global growth (512 -> 513) and a Local ring wrap (639 -> 640).
    const direct = await model.greedy([next], position);
    const restored = await model.restoreCache(saved.snapshot);
    record("restore @" + position, "MEASURED", {elapsedMs: restored.elapsedMs, copiedBytes: restored.copiedBytes});
    const after = checkCache(model, sequence.slice(0, position), "restored checkpoint @" + position);
    check("metadata restored @" + position, JSON.stringify(after.layers) === JSON.stringify(before.layers) && restored.copiedBytes === saved.copiedBytes);
    check("K/V sampled bytes @" + position, sameArray(sample, await sampleKV(device, model)), {words: sample.length});
    const replay = await model.greedy([next], position);
    compareLogits("identical continuation @" + position, direct.logits, replay.logits, true);
    const released = await model.releaseCache(saved.snapshot);
    record("release snapshot @" + position, "MEASURED", released);
    return position + 1;
}

async function runSuite(device, model, profile, bufferSummary) {
    await applyPrefillProfile(model, profile, settings);
    record("profile", "INFO", model.prefillProfile);
    const A = model.defaultState;
    const baselinePrompt = sequence.slice(0, 483);
    const stablePrefix = baselinePrompt.slice(0, 320);
    const fallbackIds = [...sequence.slice(0, 32), 999, 2364, 528, 886, 107, 155122, 20124, 13315];
    record("initial cache inventory", "INFO", model.stateSummary());

    // One full reference, then a 320-token reusable prefix and 163-token suffix.
    const baseline = await timedGreedy(model, baselinePrompt, 0);
    record("full 483-token reference", "MEASURED", {elapsedMs: baseline.elapsedMs});
    checkCache(model, baselinePrompt, "reference");
    const baseSample = await sampleKV(device, model);
    const saved483 = await model.saveCache();
    record("save @483", "MEASURED", {elapsedMs: saved483.elapsedMs, copiedBytes: saved483.copiedBytes});
    const rewound = await model.rewindCache(stablePrefix.length);
    record("rewind to 320", "MEASURED", rewound);
    const clone = await model.cloneState();
    const B = clone.state;
    record("clone prefix @320", "MEASURED", {elapsedMs: clone.elapsedMs, copiedBytes: clone.copiedBytes, inventory: model.stateSummary()});
    const beforeSwitch = bufferSummary();
    const switchToB = await model.activateState(B);
    const afterSwitch = bufferSummary();
    check("state switch allocates no buffers", afterSwitch.created === beforeSwitch.created && afterSwitch.destroyed === beforeSwitch.destroyed, {elapsedMs: switchToB.elapsedMs});
    check("state buffers are distinct", model.caches[13].k !== model._states.states.get(A).caches[13].k);
    const cached = await model.prefillWithCache(baselinePrompt);
    check("partial prefill 320 + 163", cached.cache.reused === 320 && cached.cache.computed === 163 && cached.cache.fallback === null, cached.cache);
    compareLogits("partial vs full prefill", baseline.out.logits, cached.logits);
    record("483-token latency comparison", "MEASURED", {
        fullMs: baseline.elapsedMs,
        cachedMs: cached.cache.totalMs,
        cloneMs: clone.elapsedMs,
        switchMs: switchToB.elapsedMs,
        withCloneAndSwitchMs: cached.cache.totalMs + clone.elapsedMs + switchToB.elapsedMs,
        speedup: baseline.elapsedMs / cached.cache.totalMs,
        includingCloneAndSwitchSpeedup: baseline.elapsedMs / (cached.cache.totalMs + clone.elapsedMs + switchToB.elapsedMs)
    });
    checkCache(model, baselinePrompt, "cached B");
    const hit = await model.preparePrefix(baselinePrompt);
    check("full prefix hit computes zero tokens", hit.computed === 0 && hit.reused === 483, hit);
    const exact = await model.prefillWithCache(baselinePrompt);
    check("identical prompt recomputes only final token", exact.cache.computed === 1 && exact.cache.reused === 482, exact.cache);
    compareLogits("exact prompt hit logits", baseline.out.logits, exact.logits);
    const switchToA = await model.activateState(A);
    checkCache(model, stablePrefix, "A preserved while B ran");
    record("switch back to A", "MEASURED", switchToA);
    await model.activateState(B);
    const bSample = await sampleKV(device, model);
    const restored483 = await model.restoreCache(saved483.snapshot, {state: A});
    record("restore into inactive A", "MEASURED", restored483);
    check("inactive restore did not change B", sameArray(bSample, await sampleKV(device, model)) && model.activeState === B);
    await model.activateState(A);
    checkCache(model, baselinePrompt, "A restored");
    check("snapshot @483 sampled K/V exactly restored", sameArray(baseSample, await sampleKV(device, model)), {words: baseSample.length});

    // Check budget failure before touching GPU allocations or either live state.
    const inventory = model.stateSummary();
    const preBudget = bufferSummary();
    model.setCacheBudget(inventory.allocatedBytes);
    try {
        await rejectExpected("budget rejects new state", () => model.createState(), e => e instanceof CacheBudgetError);
        await rejectExpected("budget rejects snapshot", () => model.saveCache(), e => e instanceof CacheBudgetError);
        await rejectExpected("budget rejects restore peak", () => model.restoreCache(saved483.snapshot), e => e instanceof CacheBudgetError);
        check("budget leaves inventory and allocation unchanged", JSON.stringify(model.stateSummary().entries) === JSON.stringify(inventory.entries) && preBudget.created === bufferSummary().created);
    } finally {
        model.setCacheBudget();
    }

    // Compute a short reference in B for the later unsafe-ring fallback test.
    await model.activateState(B);
    model.resetCache();
    const fallbackReference = await model.greedy(fallbackIds, 0);
    await model.activateState(A);
    await model.releaseState(B);
    await model.releaseCache(saved483.snapshot);
    await rejectExpected("released state cannot be activated", () => model.activateState(B), e => /released/.test(String(e)));
    check("only default state remains before long test", model.stateSummary().states === 1 && model.stateSummary().snapshots === 0);

    // Continue one reference trajectory rather than recomputing long prefixes.
    // Each save/restore pair is checked against identical one-token continuation.
    let pos = 483;
    for (const end of boundaries) {
        if (pos < end) await model.greedy(sequence.slice(pos, end), pos);
        pos = await checkpoint(device, model, end);
    }
    const multiwrap = 1301;
    record("long continuation begin", "INFO", {from: pos, to: multiwrap});
    await model.greedy(sequence.slice(pos, multiwrap), pos);
    const long = checkCache(model, sequence.slice(0, multiwrap), "two-wrap state");
    check("local wraps and global growth", long.layers[13].oldest === multiwrap - 639 && long.layers[14].capacity === 2048, long.layers[13]);
    const longSample = await sampleKV(device, model);
    const late = await model.saveCache();
    record("save after two wraps", "MEASURED", {elapsedMs: late.elapsedMs, copiedBytes: late.copiedBytes, inventory: model.stateSummary()});
    const minimum = long.layers[13].oldest + 512;
    check("conservative rewind boundary", model.canRewindCache(minimum) && !model.canRewindCache(minimum - 1), {minimum});
    await rejectExpected("reject overwritten rewind", () => model.rewindCache(minimum - 1), e => /overwritten/.test(String(e)));
    await model.rewindCache(minimum);
    check("rewind preserves physical oldest", model.stateInfo().layers[13].oldest === long.layers[13].oldest && !model.canRewindCache(minimum - 1));
    // Mutate the branch and restore without relying on stale ring slots.
    const branch = [999, 886, 528];
    await model.greedy(branch, minimum);
    checkCache(model, [...sequence.slice(0, minimum), ...branch], "divergent wrapped branch");
    const restore1 = await model.restoreCache(late.snapshot);
    record("restore after divergent branch", "MEASURED", restore1);
    check("wrapped snapshot bytes", sameArray(longSample, await sampleKV(device, model)), {words: longSample.length});
    checkCache(model, sequence.slice(0, multiwrap), "wrapped restore");
    const suffix = sequence.slice(multiwrap, multiwrap + 16);
    const first = await model.greedy(suffix, multiwrap);
    const restore2 = await model.restoreCache(late.snapshot);
    record("second restore of same snapshot", "MEASURED", restore2);
    check("snapshot remains immutable after use", sameArray(longSample, await sampleKV(device, model)));
    const second = await model.greedy(suffix, multiwrap);
    compareLogits("multiwrap identical replay", first.logits, second.logits, true);
    checkCache(model, sequence.slice(0, multiwrap + suffix.length), "multiwrap replay");
    await model.releaseCache(late.snapshot);

    const fallback = await model.prefillWithCache(fallbackIds);
    check("overwritten prefix falls back to full prefill", fallback.cache.matched === 32 && fallback.cache.reused === 0 && fallback.cache.fallback === "ring-overwritten", fallback.cache);
    compareLogits("fallback vs fresh full prefill", fallbackReference.logits, fallback.logits, true);
    checkCache(model, fallbackIds, "fallback state");
    await applyPrefillProfile(model, profile, {...settings, block: 16});
    const changed = await model.prefillWithCache(fallbackIds);
    check("profile signature changes invalidate reuse", changed.cache.fallback === "profile-changed" && changed.cache.reused === 0, changed.cache);
    compareLogits("changed partition vs original", fallbackReference.logits, changed.logits);
    await applyPrefillProfile(model, profile, settings);
    model.resetCache();
    checkCache(model, [], "reset default");
    check("all temporary states and snapshots released", model.stateSummary().states === 1 && model.stateSummary().snapshots === 0, model.stateSummary());
}

async function run() {
    if (busy) return;
    busy = true;
    $("run").disabled = true;
    $("log").textContent = "";
    const optimized = $("profile").value;
    const bits = Number($("bits").value);
    report = {version: "inference-state-b1", userAgent: navigator.userAgent, profile: optimized, bits, source: $("source").value, fixture: sequence, tests: [], completed: false, passed: false};
    let device, model, scopes = 0, summary;
    const gpuErrors = [];
    try {
        const adapter = await navigator.gpu?.requestAdapter({powerPreference: "high-performance"});
        if (!adapter) throw new Error("No WebGPU adapter");
        const timestamp = adapter.features.has("timestamp-query");
        device = await adapter.requestDevice({requiredFeatures: timestamp ? ["timestamp-query"] : []});
        device.lost.then(info => { if (info.reason !== "destroyed") { gpuErrors.push(info.message); record("device lost", "FAIL", info.message); report.passed = false; persist(); } });
        device.addEventListener("uncapturederror", e => gpuErrors.push(e.error.message));
        device.pushErrorScope("out-of-memory");
        scopes++;
        device.pushErrorScope("validation");
        scopes++;
        summary = trackBuffers(device);
        record("device", "INFO", {timestamp, workgroupMemory: device.limits.maxComputeWorkgroupStorageSize});
        const {reader, headReader} = await modelFiles(bits);
        model = new Gemma4WebGPU(device, reader, {maxSeq: 4096, headReader, log});
        await model.load();
        await device.queue.onSubmittedWorkDone();
        await runSuite(device, model, optimized, summary);
        model.dispose();
        model = null;
        await device.queue.onSubmittedWorkDone();
        const balance = summary();
        check("buffer disposal balance", balance.live === 0, balance);
        const validation = await device.popErrorScope();
        scopes--;
        const oom = await device.popErrorScope();
        scopes--;
        check("GPU validation and OOM scopes", !validation && !oom && gpuErrors.length === 0, {validation: validation?.message ?? null, outOfMemory: oom?.message ?? null, gpuErrors});
        report.completed = true;
        report.passed = true;
    } catch (error) {
        record("execution", "ERROR", String(error.stack || error));
    } finally {
        try { model?.dispose(); } catch (error) { record("dispose", "ERROR", String(error)); }
        while (scopes > 0) {
            scopes--;
            try { const error = await device.popErrorScope(); if (error) record("GPU scope", "FAIL", error.message); } catch (error) { record("GPU scope", "ERROR", String(error)); }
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
    a.download = "gemma4-inference-state-report.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
