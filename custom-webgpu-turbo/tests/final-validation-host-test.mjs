// Run from gemma4-js: node custom-webgpu-turbo/tests/final-validation-host-test.mjs
// Actual state/cache metadata and ownership APIs with a fake GPU; no WGSL or
// model weights. Tests the test harness itself, not the model's arithmetic.
import assert from "node:assert/strict";
import fs from "node:fs";
import { checkPrecision, validateFixture, runFinalCompact, runFinalStress } from "./final-validation.js";
import { PRECISION_PRESETS } from "../precision-config.js";

globalThis.GPUBufferUsage = {STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16};
const {Gemma4WebGPU, KVCache} = await import("../gemma4-webgpu.js");
const {InferenceStates} = await import("../inference-state.js");
const {validateKVPrecision} = await import("../kv-precision.js");
const {validateProjectionPrecision} = await import("../projection-precision.js");

const historical = JSON.parse(fs.readFileSync(new URL("./final-reference-fixture.json", import.meta.url), "utf8"));
const pattern = [2364, 155122, 12705, 20124, 528, 886, 13315, 236761, 107];
const fixture = (length, salt = 0) => [2, ...Array.from({length: length - 1}, (_, i) => pattern[(i + salt) % pattern.length])];
const settings = {bits: 8, profile: "wideDot4", context: 550, forced: 24, agents: 5, rounds: 5, stressContext: 550, budget: 192};
validateFixture(historical, settings, fixture(550));
for (const preset of [PRECISION_PRESETS.native8, PRECISION_PRESETS.nativeTile8]) {
    validateKVPrecision(preset.kvCacheDtype, preset.attentionDtype);
    validateProjectionPrecision(preset.activationDtype, preset.projectionDtype);
    checkPrecision({...preset, accumulation: "fp32", headBits: 8}, preset, 8);
}

function mockModel() {
    let bytes = 0;
    let peakBytes = 0;
    const inventory = () => ({supported: true, incomplete: false, bytes, peakBytes});
    const device = {
        createBuffer({size}) {
            bytes += size;
            peakBytes = Math.max(peakBytes, bytes);
            return {size, destroyed: false, destroy() {
                if (!this.destroyed) { bytes -= this.size; this.destroyed = true; }
            }};
        },
        createCommandEncoder() {
            return {copyBufferToBuffer(source, from, target, to, size) {
                assert.ok(!source.destroyed && !target.destroyed);
                assert.ok(from + size <= source.size && to + size <= target.size);
            }, finish() {return {};}};
        },
        queue: {submit() {}, async onSubmittedWorkDone() {}},
        pushErrorScope() {}, async popErrorScope() {return null;}
    };
    const model = Object.create(Gemma4WebGPU.prototype);
    Object.assign(model, {
        device, loaded: true, maxSeq: 1024, vocab: 262144, _busy: false, _disposed: false, _deviceLost: null,
        layers: Array.from({length: 35}, (_, i) => ({i, s: {shared: i >= 15, full: (i + 1) % 5 === 0, headDim: (i + 1) % 5 === 0 ? 512 : 256}})),
        ops: {bindings: {clear() {}}, scratch: {trim() {}, summary() {return {live: 0};}}, packCacheRows() {}},
        kvCacheDtype: "int8", attentionDtype: "fp32"
    });
    model._cacheSignature = () => "mock-profile";
    const makeCache = layer => new KVCache(device, layer.s.headDim, 1024, `mock-${layer.i}`, !layer.s.full, null, "int8");
    model._states = new InferenceStates(model, makeCache);
    model._states.active.caches = model.layers.map(layer => layer.s.shared ? null : makeCache(layer));
    model._forward = async function(ids, startPos) {
        this._validateForward(ids, startPos);
        for (let offset = 0; offset < ids.length; offset += 32) {
            const block = ids.slice(offset, offset + 32);
            const pos = startPos + offset;
            this._states.ensureGrowth(pos + block.length);
            const garbage = [];
            for (const cache of this.caches.filter(Boolean)) cache.append(device.createCommandEncoder(), null, null, block.length, pos, garbage, this.ops);
            garbage.forEach(buffer => buffer.destroy());
            const record = this._states.active;
            record.tokens.push(...block);
            record.signature = "mock-profile";
            record.shared = {sliding: record.caches[13], full: record.caches[14]};
        }
        return {destroy() {}};
    };
    model._greedy = async function(ids, startPos) {
        await this._forward(ids, startPos);
        const position = startPos + ids.length;
        const nextTokenId = historical.expectedIds[position - 550] ?? ((ids.at(-1) + position + 1) % this.vocab);
        return {nextTokenId, value: 10, min: -10};
    };
    return {model, inventory, dispose() {model._states.dispose(); assert.equal(bytes, 0);}};
}
const m = mockModel();
const hooks = {inventory: m.inventory, checkStop() {}, checkpoint() {}, persist() {}, fixture};
const entry = {mode: "nativeTile8"};
await runFinalCompact(m.model, settings, entry, historical, hooks);
assert.equal(entry.finalCompact.repeatMatches, true);
assert.ok(entry.finalCompact.runs.every(run => run.argmaxMatches === 25));
await runFinalStress(m.model, settings, entry, hooks);
assert.equal(entry.stress.status, "pass");
assert.equal(entry.stress.completedCalls, 25);
assert.equal(entry.stress.rounds.flat().reduce((sum, call) => sum + call.decodeMs.length, 0), 400);
assert.ok(entry.stress.rounds.at(-1)[0].working.local.oldest > 0);
assert.equal(entry.stress.final.allocatedBytes, entry.stress.initial.allocatedBytes);
assert.ok(entry.stress.checks.every(check => check.passed));
m.dispose();
console.log("PASS compact 2 x 25; 5 x 5 stress, 400 decode calls, ring wrap, snapshot, rewind and release (mock GPU)");

const failed = mockModel();
const badEntry = {mode: "nativeTile8"};
await assert.rejects(runFinalStress(failed.model, {...settings, rounds: 1}, badEntry, {
    ...hooks, inventory: failed.inventory,
    checkpoint(text) {if (text.includes("decode 3/16")) throw new Error("simulated failure");}
}), /simulated failure/);
assert.equal(badEntry.stress.status, "fail");
assert.equal(badEntry.stress.final.states, 1);
assert.equal(badEntry.stress.final.allocatedBytes, badEntry.stress.initial.allocatedBytes);
failed.dispose();
console.log("PASS injected failure preserves report and releases working/retained states (mock GPU)");
