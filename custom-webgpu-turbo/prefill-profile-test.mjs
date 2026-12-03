import assert from "node:assert/strict";
import { resolvePrefillProfile, applyPrefillProfile, tunePrefillProfile } from "./prefill-profile.js";

globalThis.GPUBufferUsage = {STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, MAP_READ: 16};
const { summarizeTimestamps, newExecutionStats, setExecutionTest, profileEncoder, submitProfileEncoder } = await import("./gpu-runtime.js?v=turbo-prefill-v2");

// Profiles use the actual production configuration API. Fake only the GPU operations.
const calls = [];
const model = {
    maxSeq: 1024,
    ops: {
        async preparePrefillTile(rows) { calls.push(["prepareTile", rows]); },
        async preparePrefillGate() { calls.push(["prepareGate"]); },
        async preparePrefillVariant(name) { calls.push(["prepareVariant", name]); },
        setPrefillTile(rows) { this.rows = rows; },
        setPrefillVariant(name) { this.variant = name; },
        setPrefillGate(enabled) { this.fusion = enabled; }
    },
    resets: 0,
    resetCache() { this.resets++; },
    async forwardBlock(ids, pos, options) {
        assert.equal(ids.length, 32);
        assert.equal(pos, 0);
        assert.equal(options.measureCompute, true);
        this.lastBlockComputeMs = {wide: 30, dot4: 20, wideDot4: 10}[this.prefillProfile.profile];
        return {destroy() { calls.push(["destroy"]); }};
    }
};

assert.deepEqual(resolvePrefillProfile("legacy"), {rows: 8, fusion: false, tile: "standard", dot4: false, block: 128, fence: 0, grouping: 0});
for (const [profile, variant] of [["wide", "wide"], ["dot4", "dot4"], ["wideDot4", "wideDot4"]]) {
    const config = await applyPrefillProfile(model, profile);
    assert.equal(model.ops.rows, 16);
    assert.equal(model.ops.fusion, true);
    assert.equal(model.ops.variant, variant);
    assert.equal(model.prefillBlockSize, 32);
    assert.equal(model.prefillFenceEvery, 5);
    assert.equal(config.profile, profile);
}
await applyPrefillProfile(model, "wide", {fusion: false, grouping: 4, fence: 10, block: 64});
assert.equal(model.ops.fusion, false);
assert.equal(model.ops.variant, "wide");
assert.equal(model.prefillPassLimit, 4);
assert.equal(model.prefillFenceEvery, 10);
assert.equal(model.prefillBlockSize, 64);
await applyPrefillProfile(model, "legacy", {rows: 32, block: 32});
assert.equal(model.ops.rows, 32);
assert.equal(model.ops.variant, null);
assert.equal(model.ops.fusion, false);
await applyPrefillProfile(model, "legacy");
assert.equal(model.ops.rows, 8);
assert.equal(model.prefillBlockSize, 128);
assert.equal(model.prefillFenceEvery, 0);
assert.equal(model.prefillPassLimit, 0);
for (const invalid of [{rows: 7}, {rows: 8, fusion: true}, {rows: 32, dot4: true}, {rows: 8, tile: "wide"}, {block: 256}, {fence: 3}, {grouping: 7}]) {
    assert.throws(() => resolvePrefillProfile("legacy", invalid));
}
assert.throws(() => resolvePrefillProfile("invalid"));
console.log("PASS production profile defaults, switch, independent controls and incompatible option rejection");

const tuned = await tunePrefillProfile(model, Array(32).fill(2));
assert.equal(tuned.mode, "wideDot4");
assert.equal(model.prefillProfile.profile, "wideDot4");
assert.equal(calls.filter(c => c[0] === "destroy").length, 12);
assert.equal(model.resets, 13);
assert.equal(tuned.samples.wide.length, 3);
await assert.rejects(() => tunePrefillProfile(model, [2]), /32 valid tokens/);
console.log("PASS Auto median selection, warmups, sample disposal and cache resets (mock inference)");

const records = [
    {group: "PLE row dequant", label: "ple-row-dequant", phase: "input", position: 0},
    {group: "MLP", label: "w4", phase: "forward", position: 0},
    {group: "Final norm", label: "norm", phase: "forward", position: 0},
    {group: "PLE row dequant", label: "ple-row-dequant", phase: "input", position: 32},
    {group: "MLP", label: "w4", phase: "forward", position: 32}
];
const ticks = new BigUint64Array([0n, 1000000n, 9000000n, 11000000n, 12000000n, 13000000n, 20000000n, 21000000n, 31000000n, 33000000n]);
const timing = summarizeTimestamps(records, ticks);
assert.equal(timing.spanMs, 33);
assert.equal(timing.totalMs, 7);
assert.equal(timing.inputPassMs, 2);
assert.deepEqual(timing.forwardBlocks, [{position: 0, passMs: 3, spanMs: 4}, {position: 32, passMs: 2, spanMs: 2}]);
console.log("PASS timestamp phase split excludes input and inter-block gaps from forward block spans");

let opened = false;
const order = [];
const device = {
    createCommandEncoder() {
        return {
            beginComputePass() {
                assert.equal(opened, false);
                opened = true;
                order.push("begin");
                return {
                    setPipeline() {}, setBindGroup() {},
                    dispatchWorkgroups() { assert.equal(opened, true); order.push("dispatch"); },
                    end() { assert.equal(opened, true); opened = false; order.push("end"); }
                };
            },
            copyBufferToBuffer() { assert.equal(opened, false); order.push("copy"); },
            finish() { assert.equal(opened, false); order.push("finish"); return {}; }
        };
    },
    queue: {submit() { order.push("submit"); }}
};
const stats = newExecutionStats(4);
setExecutionTest(device, stats);
const encoder = profileEncoder(device, "MLP");
for (let i = 0; i < 5; i++) encoder.run({}, {}, 1, 1, "test");
encoder.copyBufferToBuffer({}, 0, {}, 0, 4);
encoder.run({}, {}, 1, 1, "test");
submitProfileEncoder(device, encoder);
setExecutionTest(device, null);
assert.deepEqual(order, ["begin", "dispatch", "dispatch", "dispatch", "dispatch", "end", "begin", "dispatch", "end", "copy", "begin", "dispatch", "end", "finish", "submit"]);
assert.equal(stats.passes, 3);
assert.equal(stats.dispatches, 6);
assert.equal(stats.copies, 1);
console.log("PASS grouped pass limit, copy barrier, finish and submission ordering (mock GPU)");

const { Gemma4WebGPU } = await import("./gemma4-webgpu.js?v=cache-state-b1");
const blocks = [];
let waits = 0;
let released = 0;
const splitModel = {
    maxSeq: 1024,
    prefillBlockSize: 32,
    device: {queue: {async onSubmittedWorkDone() { waits++; }}},
    _assertIdle: Gemma4WebGPU.prototype._assertIdle,
    _exclusive: Gemma4WebGPU.prototype._exclusive,
    _forward: Gemma4WebGPU.prototype._forward,
    _validateForward(ids, pos) { assert.equal(pos, 13); assert.equal(ids.length, 99); },
    async _trackedBlock(ids, pos) {
        blocks.push([ids.length, pos]);
        return {destroy() { released++; }};
    }
};
const last = await Gemma4WebGPU.prototype.forward.call(splitModel, Array(99).fill(2), 13);
assert.deepEqual(blocks, [[32, 13], [32, 45], [32, 77], [3, 109]]);
assert.equal(waits, 3);
assert.equal(released, 3);
last.destroy();
assert.equal(released, 4);
console.log("PASS production forward block splitting and hidden buffer ownership (mock GPU)");

const groupedModel = {
    prefillPassLimit: 4,
    device,
    executionStats: null,
    async _forwardBlock(ids) {
        assert.equal(this.executionStats?.passLimit, ids.length > 1 ? 4 : undefined);
        if (ids[0] === 3) throw new Error("test failure");
        return 42;
    }
};
assert.equal(await Gemma4WebGPU.prototype._runBlock.call(groupedModel, [2, 2], 0), 42);
assert.equal(groupedModel.executionStats, null);
assert.equal(await Gemma4WebGPU.prototype._runBlock.call(groupedModel, [2], 0), 42);
await assert.rejects(() => Gemma4WebGPU.prototype._runBlock.call(groupedModel, [3, 2], 0), /test failure/);
assert.equal(groupedModel.executionStats, null);
assert.equal(typeof profileEncoder(device, "test").run, "undefined");
console.log("PASS grouping scope is prefill-only and clears after success/failure (mock GPU)");
