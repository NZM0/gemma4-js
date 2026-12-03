import assert from "node:assert/strict";

globalThis.GPUBufferUsage = {STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, MAP_READ: 16};
const {Gemma4WebGPU, CacheBudgetError} = await import("./gemma4-webgpu.js?v=cache-state-b1");
const {applyPrefillProfile, tunePrefillProfile} = await import("./prefill-profile.js?v=cache-state-b1");
const {commonPrefixLength} = await import("./inference-state.js?v=cache-state-b1");

// Real production state manager + KVCache.append/copyTo, simulated WebGPU memory.
// Transformer arithmetic and the LM head alone are replaced by deterministic fixtures.
function fakeDevice() {
    const live = new Set();
    const scopes = [];
    const stats = {creates: 0, destroys: 0, copies: 0, bytes: 0, fences: 0};
    const device = {
        live, scopes, stats,
        limits: {maxComputeWorkgroupStorageSize: 16384},
        allocationFailure: null,
        scopedError: null,
        fenceGate: null,
        createBuffer({size, usage = 0, label = ""}) {
            if (this.allocationFailure !== null) {
                if (this.allocationFailure-- === 0) {
                    this.allocationFailure = null;
                    throw new Error("Injected allocation failure");
                }
            }
            const buffer = {
                size, usage, label, data: new Float32Array(size / 4),
                destroy() {
                    assert(live.delete(buffer), "double destroy: " + label);
                    stats.destroys++;
                }
            };
            live.add(buffer);
            stats.creates++;
            return buffer;
        },
        createShaderModule({code}) {
            return {code, async getCompilationInfo() { return {messages: []}; }};
        },
        createComputePipeline({label}) { return {label}; },
        async createComputePipelineAsync(options) { return this.createComputePipeline(options); },
        createCommandEncoder() {
            const commands = [];
            return {
                copyBufferToBuffer(src, a, dst, b, size) {
                    assert(live.has(src) && live.has(dst));
                    assert(src !== dst && size > 0 && a % 4 === 0 && b % 4 === 0 && size % 4 === 0);
                    assert(a + size <= src.size && b + size <= dst.size);
                    assert(src.usage & GPUBufferUsage.COPY_SRC);
                    assert(dst.usage & GPUBufferUsage.COPY_DST);
                    commands.push(() => {
                        dst.data.set(src.data.subarray(a / 4, (a + size) / 4), b / 4);
                        stats.copies++;
                        stats.bytes += size;
                    });
                },
                finish() { return commands; }
            };
        },
        pushErrorScope(filter) { scopes.push(filter); },
        async popErrorScope() {
            const filter = scopes.pop();
            assert(filter);
            if (device.scopedError?.filter === filter) {
                const error = device.scopedError;
                device.scopedError = null;
                return error;
            }
            return null;
        },
        queue: {
            writeBuffer(buffer, offset, source, sourceOffset, length) {
                assert(live.has(buffer));
                new Uint8Array(buffer.data.buffer).set(new Uint8Array(source, sourceOffset, length), offset);
            },
            submit(lists) { for (const list of lists) for (const command of list) command(); },
            async onSubmittedWorkDone() {
                stats.fences++;
                if (device.fenceGate) await device.fenceGate;
            }
        }
    };
    return device;
}

const sequence = n => Array.from({length: n}, (_, i) => (i * 73 + (i >> 3) * 11 + 2) % 251);
const value = (id, pos, layer, dim) => id + pos * 256 + layer * 2 + dim;

function assertBytes(model, expected, handle = model.activeState) {
    const info = model.stateInfo(handle);
    const record = model._states.states.get(handle) ?? model._states.snapshots.get(handle);
    assert.deepEqual(info.tokenIds, expected);
    assert.equal(info.position, expected.length);
    assert.equal(info.valid, true);
    assert.equal(record.caches.length, 35);
    for (let i = 0; i < 35; i++) {
        const c = record.caches[i];
        if (i >= 15) {
            assert.equal(c, null);
            continue;
        }
        assert.equal(c.length, expected.length);
        assert(c.oldest >= 0 && c.length - c.oldest <= c.capacity);
        if (!c.sliding) assert.equal(c.oldest, 0);
        else assert(c.oldest <= Math.max(0, c.length - 512));
        for (let p = c.oldest; p < c.length; p++) {
            const offset = (p % c.capacity) * c.headDim;
            for (let d = 0; d < c.headDim; d++) {
                const v = value(expected[p], p, i, d);
                assert.equal(c.k.data[offset + d], v, `K layer ${i} pos ${p}`);
                assert.equal(c.v.data[offset + d], -v - 1, `V layer ${i} pos ${p}`);
            }
        }
    }
    if (expected.length) {
        assert.equal(record.shared.sliding, record.caches[13]);
        assert.equal(record.shared.full, record.caches[14]);
    } else assert.deepEqual(record.shared, {});
    return info;
}

function expectedLogits(ids) {
    let sum = 0;
    for (let i = 0; i < ids.length; i++) sum = (sum + value(ids[i], i, 14, 0)) % 123457;
    let recent = 0;
    for (let i = Math.max(0, ids.length - 512); i < ids.length; i++) recent = (recent + value(ids[i], i, 13, 0)) % 34567;
    return new Float32Array([sum, recent, -sum - 1, -recent - 1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]);
}

function fixtureModel(maxSeq = 4096) {
    const device = fakeDevice();
    const model = new Gemma4WebGPU(device, null, {maxSeq});
    model.layers = Array.from({length: 35}, (_, i) => ({i, s: {shared: i >= 15, full: (i + 1) % 5 === 0, headDim: (i + 1) % 5 === 0 ? 4 : 2}, linear: {}, norm: {}}));
    // Small widths keep the CPU test cheap; production cache classes, ownership,
    // offsets, copy ranges, and block partitioning are unchanged.
    model.caches.push(...model.layers.map(layer => layer.s.shared ? null : model._states.makeCache(layer)));
    model.vocab = 262144;
    model.loaded = true;
    model.prefillBlockSize = 32;
    model.failBlock = false;
    model.blocks = [];
    model._forwardBlock = async function(ids, startPos) {
        this.blocks.push({position: startPos, rows: ids.length});
        const garbage = [];
        const inputs = [];
        const encoder = this.device.createCommandEncoder();
        for (let i = 0; i < 15; i++) {
            const c = this.caches[i];
            const usage = GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
            const k = device.createBuffer({size: ids.length * c.headDim * 4, usage});
            const v = device.createBuffer({size: k.size, usage});
            for (let r = 0; r < ids.length; r++) for (let d = 0; d < c.headDim; d++) {
                const x = value(ids[r], startPos + r, i, d);
                k.data[r * c.headDim + d] = x;
                v.data[r * c.headDim + d] = -x - 1;
            }
            inputs.push(k, v);
            c.append(encoder, k, v, ids.length, startPos, garbage);
            if (this.failBlock && i === 2) {
                device.queue.submit([encoder.finish()]);
                [...inputs, ...garbage].forEach(b => b.destroy());
                this.failBlock = false;
                throw new Error("Injected partial forward failure");
            }
            if (i === 13) this.shared.sliding = c;
            if (i === 14) this.shared.full = c;
        }
        device.queue.submit([encoder.finish()]);
        [...inputs, ...garbage].forEach(b => b.destroy());
        const length = startPos + ids.length;
        const global = this.caches[14];
        const local = this.caches[13];
        let sum = 0;
        let recent = 0;
        for (let p = 0; p < length; p++) sum = (sum + global.k.data[p * global.headDim]) % 123457;
        for (let p = Math.max(0, length - 512); p < length; p++) recent = (recent + local.k.data[(p % local.capacity) * local.headDim]) % 34567;
        const hidden = device.createBuffer({size: 40, usage: GPUBufferUsage.COPY_SRC});
        hidden.data.set([sum, recent, -sum - 1, -recent - 1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]);
        this.lastBlockComputeMs = {wide: 30, dot4: 20, wideDot4: 10}[this.prefillProfile?.profile] ?? 40;
        return hidden;
    };
    model._logits = async h => h.data.slice();
    model._compactLogits = async h => ({nextTokenId: h.data.indexOf(Math.max(...h.data)), value: Math.max(...h.data)});
    return model;
}

function pass(message) { console.log("PASS " + message); }
const model = fixtureModel();
const device = model.device;
const initialBytes = model.stateSummary().allocatedBytes;
const A = model.defaultState;
const ids = sequence(1400);

// Keep low-level compatibility and test exact contents over all six boundaries.
let pos = 0;
for (const end of [483, 511, 512, 513, 638, 639, 640]) {
    const result = await model.greedy(ids.slice(pos, end), pos);
    assert.deepEqual(result.logits, expectedLogits(ids.slice(0, end)));
    const info = assertBytes(model, ids.slice(0, end));
    assert.equal(info.layers[0].oldest, Math.max(0, end - 639));
    assert.equal(info.layers[4].capacity, end <= 512 ? 512 : 1024);
    pos = end;
}
pass("production KV append and logits routing across 511/512/513/638/639/640 (mock transformer)");

const save640 = await model.saveCache();
assert.equal(save640.copiedBytes, model.stateInfo().retainedBytes);
assertBytes(model, ids.slice(0, 640), save640.snapshot);
const B = await model.createState();
const copiesBefore = device.stats.copies;
const buffersBefore = device.stats.creates;
await model.activateState(B);
await model.activateState(A);
assert.equal(device.stats.copies, copiesBefore);
assert.equal(device.stats.creates, buffersBefore);
assertBytes(model, ids.slice(0, 640));
assertBytes(model, [], B);
pass("state switches share one engine and do not copy or allocate GPU buffers");

assert.equal(model.canRewindCache(513), true);
assert.equal(model.canRewindCache(512), false);
await assert.rejects(() => model.rewindCache(512), /overwritten/);
await model.rewindCache(513);
assert.equal(model.stateInfo().layers[0].oldest, 1);
assert.equal(model.canRewindCache(512), false);
const branch = [...ids.slice(0, 513), 250, 249, 248, 247];
const branchResult = await model.prefillWithCache(branch);
assert.equal(branchResult.cache.reused, 513);
assert.deepEqual(branchResult.logits, expectedLogits(branch));
assertBytes(model, branch);
assertBytes(model, ids.slice(0, 640), save640.snapshot);
pass("safe rewind rejects overwritten slots, preserves oldest after rewind and branch");

const restored = await model.restoreCache(save640.snapshot, {state: B});
assert.equal(restored.copiedBytes, save640.copiedBytes);
assertBytes(model, branch, A);
assertBytes(model, ids.slice(0, 640), B);
await model.activateState(B);
const clone = await model.cloneState();
assert.equal(clone.copiedBytes, save640.copiedBytes);
await model.activateState(clone.state);
const extended = await model.prefillWithCache(ids.slice(0, 1400));
assert.equal(extended.cache.reused, 640);
assert.deepEqual(extended.logits, expectedLogits(ids));
const longInfo = assertBytes(model, ids);
assert.equal(longInfo.layers[0].oldest, 1400 - 639);
assert.equal(longInfo.layers[4].capacity, 2048);
assertBytes(model, ids.slice(0, 640), B);
assertBytes(model, ids.slice(0, 640), save640.snapshot);
pass("GPU copy restore and clone are independent of source; two ring wraps and global growth");

const late = await model.saveCache();
assertBytes(model, ids, late.snapshot);
const alt = [...ids.slice(0, 1400), 9, 8, 7, 6];
const altResult = await model.prefillWithCache(alt);
assert.equal(altResult.cache.reused, 1400);
assert.deepEqual(altResult.logits, expectedLogits(alt));
await model.restoreCache(late.snapshot);
assertBytes(model, ids);
const altAgain = await model.prefillWithCache(alt);
assert.deepEqual(altAgain.logits, altResult.logits);
assertBytes(model, ids, late.snapshot);
assert.equal(model.canRewindCache(1278), true);
assert.equal(model.canRewindCache(1276), false);
const overwritten = [...ids.slice(0, 600), 255];
const fallback = await model.prefillWithCache(overwritten);
assert.equal(fallback.cache.matched, 600);
assert.equal(fallback.cache.reused, 0);
assert.equal(fallback.cache.fallback, "ring-overwritten");
assert.deepEqual(fallback.logits, expectedLogits(overwritten));
assertBytes(model, overwritten);
pass("wrapped Snapshot restores twice; unsafe prefix falls back to full recomputation");

// Exact prompt hit: a pure prefix needs no work; a greedy call needs the final token.
const exact = await model.preparePrefix(overwritten);
assert.equal(exact.computed, 0);
const same = await model.prefillWithCache(overwritten);
assert.equal(same.cache.reused, overwritten.length - 1);
assert.equal(same.cache.computed, 1);
assert.deepEqual(same.logits, fallback.logits);
const shorter = await model.preparePrefix(overwritten.slice(0, 550));
assert.equal(shorter.computed, 0);
assert.equal(model.stateInfo().position, 550);
const different = await model.prefillWithCache([999, 7, 8]);
assert.equal(different.cache.matched, 0);
assert.equal(different.cache.fallback, "no-reusable-prefix");
assert.deepEqual(different.logits, expectedLogits([999, 7, 8]));
assert.equal(commonPrefixLength([1, 2, 3], new Uint32Array([1, 2, 4])), 2);
pass("prefix-only full hit, exact greedy hit, shorter hit and zero-prefix fallback");

const initialPosition = model.stateInfo().position;
await assert.rejects(() => model.greedy([1], initialPosition + 1), /Invalid forward/);
await assert.rejects(() => model.greedy([model.vocab], initialPosition), /Invalid forward/);
await assert.rejects(() => model.prefillWithCache([]), /Invalid cached prefill/);
await assert.rejects(() => model.prefillWithCache(Array(4097).fill(2)), /Invalid cached prefill/);
assert.equal(model.stateInfo().position, initialPosition);
const foreign = fixtureModel(512);
await assert.rejects(() => model.activateState(foreign.defaultState), /foreign/);
foreign.dispose();
assert.equal(foreign.device.live.size, 0);
await assert.rejects(() => model.activateState({...A}), /foreign/);
await assert.rejects(() => model.releaseState(model.activeState), /active/);
await assert.rejects(() => model.releaseState(A), /default/);
pass("invalid IDs, positions, context length, foreign handles and active/default release rejected");

// Memory-budget and failure handling: no partially published state or leaked buffers.
const beforeBudget = model.stateSummary();
model.setCacheBudget(beforeBudget.allocatedBytes);
await assert.rejects(() => model.createState(), CacheBudgetError);
await assert.rejects(() => model.saveCache(), CacheBudgetError);
await assert.rejects(() => model.restoreCache(save640.snapshot), CacheBudgetError);
assert.deepEqual(model.stateSummary().entries, beforeBudget.entries);
model.setCacheBudget();
let beforeLive = device.live.size;
let before = model.stateSummary();
device.allocationFailure = 1; // fail V allocation after K allocation
await assert.rejects(() => model.createState(), /Injected allocation/);
assert.equal(device.live.size, beforeLive);
assert.deepEqual(model.stateSummary(), before);
device.allocationFailure = 7; // fail partway through copy
await assert.rejects(() => model.restoreCache(save640.snapshot), /Injected allocation/);
assert.equal(device.live.size, beforeLive);
assert.deepEqual(model.stateSummary(), before);
device.scopedError = {filter: "out-of-memory", message: "Injected scoped OOM"};
await assert.rejects(() => model.saveCache(), /scoped OOM/);
assert.equal(device.live.size, beforeLive);
assert.deepEqual(model.stateSummary(), before);
assert.equal(device.scopes.length, 0);
pass("budget and simulated allocation/OOM failures roll back state publication and GPU allocations");

// Save is not considered complete before the actual GPU fence; competing operations reject.
let unblock;
device.fenceGate = new Promise(resolve => { unblock = resolve; });
let done = false;
const pending = model.saveCache().then(result => { done = true; return result; });
await Promise.resolve();
assert.equal(done, false);
assert.throws(() => model.resetCache(), /busy/);
await assert.rejects(() => model.activateState(A), /busy/);
await assert.rejects(() => applyPrefillProfile(model, "wide"), /busy/);
unblock();
const fenced = await pending;
device.fenceGate = null;
assert.equal(done, true);
await model.releaseCache(fenced.snapshot);
pass("GPU completion is awaited before publication; concurrent operations are rejected");

// Existing Auto profile selection must not reset a populated state or a snapshot.
await applyPrefillProfile(model, "wide");
let result = await model.prefillWithCache(ids.slice(0, 32));
const preserved = model.stateInfo();
const statesBeforeTune = model.stateSummary().states;
const tuned = await tunePrefillProfile(model, ids);
assert.equal(tuned.mode, "wideDot4");
assert.deepEqual(model.stateInfo(), preserved);
assert.equal(model.stateSummary().states, statesBeforeTune);
assertBytes(model, ids.slice(0, 640), save640.snapshot);
result = await model.prefillWithCache(ids.slice(0, 33));
assert.equal(result.cache.fallback, "profile-changed");
assert.equal(result.cache.reused, 0);
assert.deepEqual(result.logits, expectedLogits(ids.slice(0, 33)));
pass("Auto uses a temporary state, leaves live prefix/snapshot intact; changed arithmetic invalidates automatic reuse");

model.failBlock = true;
await assert.rejects(() => model.greedy([2], 33), /partial forward failure/);
assert.equal(model.stateInfo().valid, false);
await assert.rejects(() => model.saveCache(), /Invalid inference state/);
await assert.rejects(() => model.greedy([2], 33), /Invalid inference state/);
result = await model.prefillWithCache(ids.slice(0, 34));
assert.equal(result.cache.fallback, "invalid-state");
assert.deepEqual(result.logits, expectedLogits(ids.slice(0, 34)));
pass("partial forward failure invalidates state; cached helper resets before recomputation (mock failure)");

await model.activateState(A);
await model.releaseState(clone.state);
await assert.rejects(() => model.activateState(clone.state), /released/);
await model.releaseState(B);
await model.releaseCache(late.snapshot);
await model.releaseCache(save640.snapshot);
assert.equal(model.stateSummary().states, 1);
assert.equal(model.stateSummary().snapshots, 0);
model.resetCache();
assertBytes(model, []);
// Growth budget must reject *before* the block writes any KV.
const capacity = model.caches[4].capacity;
if (capacity <= 1024) {
    const prefix = ids.slice(0, capacity);
    await model.preparePrefix(prefix);
    model.setCacheBudget(model.stateSummary().allocatedBytes);
    await assert.rejects(() => model.greedy([2], capacity), CacheBudgetError);
    assertBytes(model, prefix);
    model.setCacheBudget();
}
model.dispose();
model.dispose();
assert.equal(device.live.size, 0);
assert.equal(device.stats.creates, device.stats.destroys);
assert.equal(device.scopes.length, 0);
pass("release, growth budget, reset and idempotent model disposal: all mock buffers destroyed");
console.log(JSON.stringify({initialBytes, ...device.stats, live: device.live.size}));

// Check small maxSeq values with the same API (local capacity may be <512).
const small = fixtureModel(32);
await small.preparePrefix(sequence(32));
const smallSnap = await small.saveCache();
await small.rewindCache(1);
await small.restoreCache(smallSnap.snapshot);
assertBytes(small, sequence(32));
small.dispose();
assert.equal(small.device.live.size, 0);
pass("maxSeq < sliding window and snapshot disposal on model shutdown");
