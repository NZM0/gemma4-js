// Real production JS ownership, reader and state code; fake GPU arithmetic.
// Run: node custom-webgpu-turbo/tests/reliability-host-test.mjs
import assert from "node:assert/strict";

globalThis.GPUBufferUsage = {STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16, QUERY_RESOLVE: 32};
globalThis.GPUMapMode = {READ: 1};
const {fetchParameter, parameterIOStats, readRowsBounded, settleReads} = await import("../parameter-io.js");
const {RangeFile} = await import("../bundled-loader.js");
const {TurboHeadReader} = await import("../head-reader.js");
const {GPUOps, GPUProfiler, GPUW4Linear, SafeFileReader, W4PleValidationBundle, W4PleShardBundle,
    RemoteW4PleShardBundle, uploadF16, uploadF32, readF16, readF32, groupEmbeddingChunks, gatherEmbeddingRows, prepareEmbeddingGather} = await import("../gpu-runtime.js");
const {Gemma4WebGPU} = await import("../gemma4-webgpu.js");
const {runReliabilityProbe} = await import("./reliability-probe.js");
let passed = 0;
async function test(name, fn) {
    await fn();
    passed++;
    console.log(`PASS ${name}`);
}
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const originalFetch = globalThis.fetch;
async function withFetch(fetch, fn) {
    globalThis.fetch = fetch;
    try { return await fn(); }
    finally { globalThis.fetch = originalFetch; }
}
function ranged(bytes = [11, 22, 33, 44], range = "bytes 4-7/12") {
    return new Response(Uint8Array.from(bytes), {status: 206, headers: {"Content-Range": range}});
}
const rangeFile = new RangeFile("https://example.invalid/weights.bin", 12);
await test("RangeFile recovers from one fetch rejection and retains exact bytes", async () => {
    let calls = 0;
    await withFetch(async (_url, opts) => {
        assert.equal(new Headers(opts.headers).get("Range"), "bytes=4-7");
        if (++calls === 1) throw new TypeError("Load failed");
        return ranged();
    }, async () => assert.deepEqual([...new Uint8Array(await rangeFile.read(4, 8))], [11, 22, 33, 44]));
    assert.equal(calls, 2);
});
await test("temporary HTTP status and short body both retry", async () => {
    let calls = 0;
    await withFetch(async () => {
        calls++;
        if (calls === 1) return new Response("busy", {status: 503});
        if (calls === 2) return ranged([11]);
        return ranged();
    }, async () => assert.equal((await rangeFile.read(4, 8)).byteLength, 4));
    assert.equal(calls, 3);
});
await test("response-body failure retries, not only initial fetch failure", async () => {
    let calls = 0;
    await withFetch(async () => {
        if (++calls === 1) return {status: 206, headers: new Headers({"Content-Range": "bytes 4-7/12"}), bodyUsed: true,
            async arrayBuffer() { throw new TypeError("body interrupted"); }};
        return ranged();
    }, async () => assert.equal((await rangeFile.read(4, 8)).byteLength, 4));
    assert.equal(calls, 2);
});
for (const [name, response] of [
    ["404", () => new Response("missing", {status: 404})],
    ["wrong Content-Range", () => ranged([11, 22, 33, 44], "bytes 0-3/12")],
    ["server ignored Range", () => new Response(new Uint8Array(12), {status: 200})],
]) {
    await test(`${name}: fail immediately with URL/range; no retry`, async () => {
        let calls = 0;
        await withFetch(async () => { calls++; return response(); }, async () => {
            await assert.rejects(rangeFile.read(4, 8), /weights\.bin.*bytes=4-7.*attempt 1\/3/);
        });
        assert.equal(calls, 1);
    });
}
await test("permanent transport failure stops after 3 attempts and leaves no pending read", async () => {
    let calls = 0;
    await withFetch(async () => { calls++; throw new TypeError("offline"); }, async () => {
        await assert.rejects(rangeFile.read(4, 8), /weights\.bin.*bytes=4-7.*attempt 3\/3.*offline/);
    });
    assert.equal(calls, 3);
    assert.equal(parameterIOStats().pendingCount, 0);
});
await test("timeout aborts stalled request; next attempt can succeed", async () => {
    let calls = 0;
    await withFetch(async (_url, options) => {
        if (++calls > 1) return ranged();
        return new Promise((_, reject) => options.signal.addEventListener("abort", () => reject(new DOMException("timeout", "AbortError")), {once: true}));
    }, async () => {
        const data = await fetchParameter("https://example.invalid/timeout", {}, r => r.arrayBuffer(), {timeoutMs: 15, backoffMs: 1});
        assert.equal(data.byteLength, 4);
    });
    assert.equal(calls, 2);
});
await test("RangeFile global concurrency stays <=4 and releases slots on failure", async () => {
    let active = 0, peak = 0;
    await withFetch(async () => {
        active++; peak = Math.max(peak, active);
        await delay(3);
        active--;
        return ranged();
    }, async () => await Promise.all(Array.from({length: 12}, () => rangeFile.read(4, 8))));
    assert.equal(peak, 4);
    assert.equal(parameterIOStats().pendingCount, 0);
});
await test("all-settled reads drain siblings; bounded row reader stops scheduling on failure", async () => {
    let settled = false;
    await assert.rejects(settleReads([Promise.reject(new Error("first")), delay(3).then(() => { settled = true; })]), /first/);
    assert.equal(settled, true);
    let started = 0, completed = 0;
    await assert.rejects(readRowsBounded(Array.from({length: 100}, (_, i) => i), async i => {
        started++;
        if (i === 0) throw new Error("row failure");
        await delay(3); completed++;
    }), /row failure/);
    assert.ok(started <= 4);
    assert.equal(completed, started - 1);
});

for (const bits of [4, 8]) {
    await test(`INT${bits} head dedup: exact row ordering / signed values / 6 vs 12 reads`, async () => {
        const width = 1536, stride = width * bits / 8;
        const chunk = {start: 0, rows: 262144, packed: "packed", scales: "scales", packed_bytes: 262144 * stride, scales_bytes: 262144 * 96};
        let reads = 0;
        const signed = (row, col) => ((row + col) % (1 << bits)) - (1 << (bits - 1));
        const files = new Map([
            ["packed", {size: chunk.packed_bytes, slice(start, end) {
                reads++; assert.equal(end - start, stride);
                const row = start / stride, bytes = new Uint8Array(stride);
                for (let i = 0; i < width; i++) {
                    const q = signed(row, i);
                    if (bits === 8) bytes[i] = q & 255;
                    else bytes[i >> 1] |= (q & 15) << ((i & 1) * 4);
                }
                return {arrayBuffer: async () => bytes.buffer};
            }}],
            ["scales", {size: chunk.scales_bytes, slice(start, end) {
                reads++; assert.equal(end - start, 96);
                const data = new Uint16Array(48).fill(0x3f00);
                return {arrayBuffer: async () => data.buffer};
            }}]
        ]);
        const reader = new TurboHeadReader({format: "gemma4-turbo-head-v1", shape: [262144, width], group_size: 32, scale_dtype: "BF16_LE", modes: {[bits]: {chunks: [chunk]}}}, files, bits);
        const ids = [1, 7, 1, 9, 7, 1];
        const result = await reader.embeddingRows(ids);
        assert.equal(reads, 6);
        for (let row = 0; row < ids.length; row++) {
            for (let col = 0; col < width; col++) assert.equal(result[row * width + col], signed(ids[row], col) * 0.5);
        }
    });
}
await test("BF16 embedding dedup preserves exact values and order", async () => {
    const reader = new SafeFileReader(null);
    reader.header = {t: {dtype: "BF16", shape: [3, 2], data_offsets: [0, 12]}};
    let reads = 0;
    reader.rangeInTensor = async (_name, start) => {
        reads++;
        return new Uint16Array([0x3f80 + start / 4 * 128, 0xbf80]).buffer;
    };
    assert.deepEqual([...await reader.bf16Rows("t", [1, 0, 1, 2, 0])], [2, -1, 1, -1, 2, -1, 4, -1, 1, -1]);
    assert.equal(reads, 3);
});
const packed = Uint8Array.from({length: 48}, (_, i) => i);
const scales = Uint8Array.from({length: 6}, (_, i) => i + 100);
const rowIds = [2, 0, 2, 1, 0, 2];
function checkPle(out) {
    assert.equal(out.rows, rowIds.length);
    assert.deepEqual([...out.packed], rowIds.flatMap(id => [...packed.subarray(id * 16, (id + 1) * 16)]));
    assert.deepEqual([...out.scales], rowIds.flatMap(id => [...scales.subarray(id * 2, (id + 1) * 2)]));
}
let reads = 0;
function file(data, name = "shard.bin") {
    return {name, size: data.byteLength, slice(start, end) { reads++; return {arrayBuffer: async () => data.slice(start, end).buffer}; }};
}
const gatherCapture = (_device, rows, packed, scales) => ({rows, packed, scales});
await test("validation PLE dedup: same packed/scales bytes in original token order", async () => {
    const b = new W4PleValidationBundle({token_ids: [0, 1, 2], width: 32, group_size: 32, packed_row_bytes: 16, scale_row_bytes: 2}, file(packed), file(scales));
    b._dequantRowsToGpu = gatherCapture;
    reads = 0;
    checkPle(await b.rowsToGpu({}, rowIds));
    assert.equal(reads, 6);
});
const manifest = {width: 32, vocab_size: 3, quantization: {group_size: 32}, layout: {packed_row_bytes: 16, scale_row_bytes: 2, rows_per_shard: 3},
    shards: [{file: "shard.bin", row_start: 0, row_end: 3, packed_offset: 0, scales_offset: packed.length}]};
const shard = new Uint8Array([...packed, ...scales]);
await test("sharded PLE dedup: two reads per unique token, no row reorder", async () => {
    const b = new W4PleShardBundle(manifest, [file(shard)]);
    b._dequantRowsToGpu = gatherCapture;
    reads = 0;
    checkPle(await b.rowsToGpu({}, rowIds));
    assert.equal(reads, 6);
});
await test("legacy remote PLE reads each touched shard only once per block", async () => {
    const b = new RemoteW4PleShardBundle(manifest, "https://example.invalid");
    b._dequantRowsToGpu = gatherCapture;
    let calls = 0;
    b.store.fileBuffer = async () => { calls++; return shard.buffer; };
    checkPle(await b.rowsToGpu({}, rowIds));
    assert.equal(calls, 1);
});

function fakeGPU() {
    const live = new Set();
    const device = {
        live, created: 0, destroyed: 0, fail: null, features: new Set(["shader-f16", "timestamp-query"]),
        limits: {maxStorageBufferBindingSize: 1 << 29, maxBufferSize: 1 << 29, maxComputeWorkgroupStorageSize: 32768},
        hit(op, data) { if (this.fail) this.fail(op, data); },
        createBuffer({size, usage, label = ""}) {
            this.hit("createBuffer", label);
            const buffer = {size, usage, label, mapState: "unmapped",
                async mapAsync() { device.hit("mapAsync", label); this.mapState = "mapped"; },
                getMappedRange() {
                    device.hit("getMappedRange", label);
                    const values = new Float32Array(size / 4);
                    if (size === 16) values.set([3, -2, 17, 0]);
                    else values[1] = 1;
                    return values.buffer;
                },
                unmap() { this.mapState = "unmapped"; device.hit("unmap", label); },
                destroy() { assert.ok(live.delete(this), "double destroy: " + label); device.destroyed++; }};
            live.add(buffer); this.created++;
            return buffer;
        },
        createShaderModule() { this.hit("shader"); return {async getCompilationInfo() { return {messages: []}; }}; },
        createComputePipeline({label = "ple"}) { this.hit("pipeline", label); return {label, getBindGroupLayout() { return {}; }}; },
        async createComputePipelineAsync(options) { return this.createComputePipeline(options); },
        createBindGroup({entries}) {
            const buffers = entries.map(item => item.resource.buffer);
            assert.ok(buffers.every(buffer => live.has(buffer)), "binding a destroyed buffer");
            this.hit("bind", buffers.map(b => b.label));
            return {buffers};
        },
        createCommandEncoder() {
            this.hit("encoder");
            return {
                beginComputePass() { return {setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() { device.hit("dispatch"); }, end() {}}; },
                copyBufferToBuffer(src, from, dst, to, size) {
                    assert.ok(live.has(src) && live.has(dst));
                    assert.ok(from + size <= src.size && to + size <= dst.size, `${src.label} -> ${dst.label}: ${from}+${size} / ${src.size}`);
                    device.hit("copy", dst.label);
                },
                finish() { device.hit("finish"); return {}; },
            };
        },
        pushErrorScope() {}, async popErrorScope() { return null; },
        queue: {
            writeBuffer(buffer) { assert.ok(live.has(buffer)); device.hit("write", buffer.label); },
            submit() { device.hit("submit"); },
            async onSubmittedWorkDone() { device.hit("fence"); },
        },
        inventory() { return {supported: true, incomplete: false, bytes: [...live].reduce((n, b) => n + b.size, 0), created: this.created, destroyed: this.destroyed}; },
    };
    return device;
}
const err = new Error("injected GPU failure");
function failOnce(device, predicate) {
    device.fail = (op, data) => {
        if (predicate(op, data)) { device.fail = null; throw err; }
    };
}
function assertEmpty(device) {
    assert.equal(device.live.size, 0, [...device.live].map(b => `${b.label}:${b.size}`).join(", "));
    assert.equal(device.created, device.destroyed);
}
function pleDequant(device, rows = 32, nativeHalf = true) {
    const bundle = new W4PleValidationBundle({token_ids: [], width: 8960, group_size: 32, packed_row_bytes: 4480, scale_row_bytes: 560}, null, null);
    return bundle._dequantRowsToGpu(device, rows, new Uint8Array(rows * 4480), new Uint8Array(rows * 560), nativeHalf);
}
await test("successful PLE dequant transfers exactly one 573440-byte output", () => {
    const gpu = fakeGPU();
    const out = pleDequant(gpu);
    assert.equal(out.size, 573440);
    assert.equal(out.label, "token-ple-w4-dequant");
    assert.equal(gpu.live.size, 1);
    out.destroy(); assertEmpty(gpu);
});
for (const [op, match] of [
    ["write", "ple-shard-w4-packed"], ["createBuffer", "ple-shard-w4-scales"], ["write", "ple-shard-w4-scales"],
    ["createBuffer", "token-ple-w4-dequant"], ["createBuffer", "ple-shard-w4-params"], ["write", "ple-shard-w4-params"],
    ["shader", null], ["pipeline", null], ["bind", null], ["encoder", null], ["dispatch", null], ["finish", null], ["submit", null]
]) {
    await test(`PLE dequant failure ${op}${match ? "/" + match : ""}: zero owned buffers`, () => {
        const gpu = fakeGPU();
        failOnce(gpu, (key, value) => key === op && (match === null || value === match));
        assert.throws(() => pleDequant(gpu), /injected GPU failure/);
        assertEmpty(gpu);
    });
}
function inputModel(gpu, {embedding, ple} = {}) {
    const model = Object.create(Gemma4WebGPU.prototype);
    Object.assign(model, {device: gpu, headReader: {embeddingRows: embedding ?? (async ids => new Float32Array(ids.length * 1536))},
        reader: {pleRowsToGpu: ple ?? (async (_device, ids) => pleDequant(gpu, ids.length))}, ops: {nativeHalf: true, activationBytes: 2, uploadActivation: uploadF16}});
    return model;
}
for (const late of [false, true]) {
    await test(`inputBuffers: embedding fails ${late ? "after" : "before"} PLE succeeds; no 573440-byte orphan`, async () => {
        const gpu = fakeGPU();
        let produced = false;
        const model = inputModel(gpu, {
            embedding: async () => { if (late) await delay(5); throw err; },
            ple: async () => { if (!late) await delay(5); produced = true; return pleDequant(gpu); },
        });
        await assert.rejects(model.inputBuffers(Array(32).fill(1)), /injected GPU failure/);
        assert.equal(produced, true);
        assertEmpty(gpu);
    });
}
await test("inputBuffers: synchronous reader throw, successful sibling is still reclaimed", async () => {
    const gpu = fakeGPU();
    const model = inputModel(gpu, {embedding: () => {throw err;}});
    await assert.rejects(model.inputBuffers(Array(32).fill(1)), /injected GPU failure/);
    assertEmpty(gpu);
});
await test("inputBuffers: terminal PLE error drains embedding; no GPU upload", async () => {
    const gpu = fakeGPU();
    let done = false;
    const model = inputModel(gpu, {embedding: async () => {await delay(3); done = true; return new Float32Array(32 * 1536);}, ple: async () => {throw err;}});
    await assert.rejects(model.inputBuffers(Array(32).fill(1)), /injected GPU failure/);
    assert.equal(done, true);
    assertEmpty(gpu);
});
await test("inputBuffers: embedding GPU upload error after PLE succeeds frees both", async () => {
    const gpu = fakeGPU();
    failOnce(gpu, (op, label) => op === "write" && label === "token-embed");
    const model = inputModel(gpu);
    await assert.rejects(model.inputBuffers(Array(32).fill(1)), /injected GPU failure/);
    assertEmpty(gpu);
});
await test("test-page reliability probe verifies production retry and terminal embedding cleanup together", async () => {
    const gpu = fakeGPU();
    const model = inputModel(gpu, {ple: async () => { await rangeFile.read(4, 8); return pleDequant(gpu); }});
    await withFetch(async () => ranged(), async () => {
        const report = await runReliabilityProbe(model, Array(32).fill(1), () => gpu.inventory(), {network: true});
        assert.equal(report.status, "pass", JSON.stringify(report));
        assert.equal(report.bufferDelta, 0);
        assert.equal(report.retryObserved, true);
    });
    assertEmpty(gpu);
});
await test("uploadBytes write failure releases newly created allocation", () => {
    const gpu = fakeGPU();
    failOnce(gpu, op => op === "write");
    assert.throws(() => uploadF32(gpu, new Float32Array(4)), /injected GPU failure/);
    assertEmpty(gpu);
});
for (const fn of [readF16, readF32]) {
    for (const op of ["mapAsync", "getMappedRange", "unmap"]) {
        await test(`${fn.name}: ${op} exception frees readback`, async () => {
            const gpu = fakeGPU();
            const buffer = uploadF32(gpu, new Float32Array(4), GPUBufferUsage.COPY_SRC);
            failOnce(gpu, key => key === op);
            await assert.rejects(fn(gpu, buffer, 4), /injected GPU failure/);
            assert.equal(gpu.live.size, 1);
            buffer.destroy(); assertEmpty(gpu);
        });
    }
}
function makeReader(gpu) {
    return {
        info(name) {
            const layer = Number(name.match(/layers\.(\d+)/)?.[1] ?? 0);
            const hd = (layer + 1) % 5 === 0 ? 512 : 256;
            const intermediate = layer < 15 ? 6144 : 12288;
            let input = 1536, output = 1536;
            if (name.includes("per_layer_model_projection")) output = 8960;
            else if (name.includes(".q_proj")) output = hd * 8;
            else if (name.includes(".k_proj") || name.includes(".v_proj")) output = hd;
            else if (name.includes(".o_proj")) input = hd * 8;
            else if (name.includes(".gate_proj") || name.includes(".up_proj")) output = intermediate;
            else if (name.includes(".down_proj")) input = intermediate;
            else if (name.includes(".per_layer_input_gate")) output = 256;
            else if (name.includes(".per_layer_projection")) input = 256;
            if (name.endsWith("embed_tokens.weight")) return {shape: [8, 1536]};
            return {shape: [output, input / (name.endsWith("weight_packed") ? 8 : 32)]};
        },
        async bytes() { return new ArrayBuffer(4); },
        async bf16(name) { gpu.hit("norm-read", name); return new Float32Array([1]); },
        async scalarBF16(name) { gpu.hit("scalar-read", name); return 1; },
        async bf16Rows(_name, ids) { return new Float32Array(ids.length * 1536); },
        async rangeInTensor(_name, _start, size) { return new ArrayBuffer(size); },
        async pleRowsToGpu(_device, ids) { gpu.hit("ple-read"); return pleDequant(gpu, ids.length); },
    };
}
function makeModel(gpu, {bf16Head = false, embeddingGather = false} = {}) {
    const reader = makeReader(gpu);
    const headReader = bf16Head ? null : {
        vocab: 262144, bits: 8,
        async embeddingRows(ids) { gpu.hit("embedding-read"); return new Float32Array(ids.length * 1536); },
        async *uploadChunks(device) {
            yield {start: 0, rows: 262144, packed: device.createBuffer({size: 4, label: "mock-head-packed"}), scales: device.createBuffer({size: 4, label: "mock-head-scales"})};
            gpu.hit("head-after-yield");
        },
    };
    return new Gemma4WebGPU(gpu, reader, {headReader, embeddingGather, maxSeq: 1024, activationDtype: "native-fp16", projectionDtype: "fp16", projectionStorage: "native", kvCacheDtype: "int8"});
}
function assertOwned(model, gpu) {
    const owned = new Set([model.ops.dummy, model.pleNorm, model.finalNorm]);
    const linear = item => { if (item) { owned.add(item.packed); owned.add(item.scales); } };
    linear(model.topProj);
    for (const layer of model.layers) {
        Object.values(layer.linear).forEach(linear);
        Object.values(layer.norm).filter(Boolean).forEach(b => owned.add(b));
    }
    for (const chunk of model.lmChunks) for (const b of [chunk.packed, chunk.scales, chunk.buffer]) if (b) owned.add(b);
    for (const map of [model._states.states, model._states.snapshots]) for (const state of map.values()) for (const cache of state.caches) if (cache) { owned.add(cache.k); owned.add(cache.v); }
    for (const b of model.ops.uniforms.buffers.values()) owned.add(b);
    for (const bucket of model.ops.scratch.free.values()) for (const b of bucket) owned.add(b);
    for (const b of model.ops.scratch.live) owned.add(b);
    assert.equal(model.ops.scratch.live.size, 0);
    assert.deepEqual([...gpu.live].filter(b => !owned.has(b)).map(b => b.label), []);
    assert.deepEqual([...owned].filter(b => !gpu.live.has(b)).map(b => b?.label), []);
}
for (const [name, predicate, bf16Head] of [
    ["second W4 weight upload", (op, label) => op === "write" && label?.endsWith(":scales")],
    ["layer 1 partially loaded norm", (op, name) => op === "norm-read" && name.includes("layers.1.post_attention")],
    ["layer scalar after all weights/norms", (op, name) => op === "scalar-read" && name.includes("layers.2.")],
    ["KV second allocation", (op, name) => op === "createBuffer" && name === "layer2:v"],
    ["head chunk after ownership transfer", op => op === "head-after-yield"],
    ["BF16 head upload", (op, name) => op === "write" && name?.startsWith("lm-head:"), true],
]) {
    await test(`model load failure (${name}) disposes all partial model resources`, async () => {
        const gpu = fakeGPU();
        const model = makeModel(gpu, {bf16Head});
        failOnce(gpu, predicate);
        await assert.rejects(model.load(), /injected GPU failure/);
        assert.equal(model.loaded, false);
        assertEmpty(gpu);
        model.dispose(); assertEmpty(gpu);
    });
}
await test("asynchronous load GPU validation/OOM error disposes all model allocations", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu);
    let scopes = 0;
    gpu.pushErrorScope = () => { scopes++; };
    gpu.popErrorScope = async () => --scopes === 0 ? {message: "mock OOM"} : null;
    await assert.rejects(model.load(), /Model load GPU error: mock OOM/);
    assert.equal(scopes, 0);
    assert.equal(model.loaded, false);
    assertEmpty(gpu);
    model.dispose(); assertEmpty(gpu);
});
await test("head uploadChunks partial write releases the first and second buffers", async () => {
    const gpu = fakeGPU();
    const reader = Object.create(TurboHeadReader.prototype);
    const blob = new Blob([new Uint8Array(4)]);
    Object.assign(reader, {chunks: [{start: 0, rows: 1, packed: "p", scales: "s", packed_bytes: 4, scales_bytes: 4}], files: new Map([["p", blob], ["s", blob]])});
    failOnce(gpu, (op, label) => op === "write" && label === "s");
    await assert.rejects(async () => { for await (const _ of reader.uploadChunks(gpu)) assert.fail("unexpected chunk"); }, /injected GPU failure/);
    assertEmpty(gpu);
});
await test("normal actual forward / compact head path with mock arithmetic leaves only owned resources", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu);
    await model.load();
    assert.equal((await model.greedy([2, 3, 4], 0, {compact: true})).nextTokenId, 17);
    assert.equal(model.stateInfo(model.activeState).valid, true);
    assertOwned(model, gpu);
    model.dispose(); assertEmpty(gpu);
});
for (const [name, predicate, compact] of [
    ["top embedding bind", (op, labels) => op === "bind" && labels.includes("token-embed"), true],
    ["mid-layer projection bind", (op, labels) => op === "bind" && labels.some(label => label.includes("layers.2.self_attn.q_proj:packed")), true],
    ["last hidden copy", (op, label) => op === "copy" && label === "last-hidden", true],
    ["full logits readback", (op, label) => op === "mapAsync" && label === "readback-f32", false],
    ["compact logits readback", (op, label) => op === "mapAsync" && label === "readback-f32", true],
]) {
    await test(`actual model failure (${name}): no orphan, invalid state, safe cached restart`, async () => {
        const gpu = fakeGPU(), model = makeModel(gpu);
        await model.load();
        failOnce(gpu, predicate);
        await assert.rejects(model.greedy([2, 3, 4], 0, {compact}), /injected GPU failure/);
        assert.equal(model.stateInfo(model.activeState).valid, false);
        assertOwned(model, gpu);
        const result = await model.prefillWithCache([2, 3, 4], {compact: true});
        assert.equal(result.cache.fallback, "invalid-state");
        assert.equal(result.nextTokenId, 17);
        assertOwned(model, gpu);
        model.dispose(); assertEmpty(gpu);
    });
}
await test("global KV growth followed by attention failure destroys retired old buffers", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu);
    await model.load();
    await model.preparePrefix(Array(512).fill(3));
    const old = [model.caches[4].k, model.caches[4].v];
    const attention = model.ops.attention;
    let calls = 0;
    model.ops.attention = function(...args) { if (++calls === 5) throw err; return attention.apply(this, args); };
    await assert.rejects(model.greedy([3], 512, {compact: true}), /injected GPU failure/);
    model.ops.attention = attention;
    assert.ok(old.every(b => !gpu.live.has(b)));
    assert.equal(model.stateInfo(model.activeState).valid, false);
    assertOwned(model, gpu);
    model.dispose(); assertEmpty(gpu);
});
await test("terminal read error on second prefill block cleans first hidden and invalidates state", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu);
    await model.load();
    model.prefillBlockSize = 32;
    let reads = 0;
    failOnce(gpu, op => op === "embedding-read" && ++reads === 2);
    await assert.rejects(model.greedy(Array(40).fill(3), 0, {compact: true}), /injected GPU failure/);
    assert.equal(model.stateInfo(model.activeState).valid, false);
    assertOwned(model, gpu);
    model.dispose(); assertEmpty(gpu);
});
await test("final compute fence failure does not orphan last-hidden", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu);
    await model.load();
    let fences = 0;
    failOnce(gpu, op => op === "fence" && ++fences === 2);
    await assert.rejects(model.forwardBlock([2, 3], 0, {measureCompute: true}), /injected GPU failure/);
    assert.equal(model.stateInfo(model.activeState).valid, false);
    assertOwned(model, gpu);
    model.dispose(); assertEmpty(gpu);
});
await test("head encoder failure after scratch allocation releases scratch but preserves caller-owned hidden", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu);
    await model.load();
    const hidden = await model.forward([2, 3], 0);
    failOnce(gpu, op => op === "encoder");
    await assert.rejects(model.compactLogits(hidden), /injected GPU failure/);
    assert.ok(gpu.live.has(hidden));
    hidden.destroy(); assertOwned(model, gpu);
    model.dispose(); assertEmpty(gpu);
});
await test("profiler second allocation failure destroys query set and first buffer", () => {
    const gpu = fakeGPU();
    let queryAlive = false;
    gpu.createQuerySet = () => { queryAlive = true; return {destroy() {assert.ok(queryAlive); queryAlive = false;}}; };
    let allocations = 0;
    failOnce(gpu, op => op === "createBuffer" && ++allocations === 2);
    assert.throws(() => new GPUProfiler(gpu), /injected GPU failure/);
    assert.equal(queryAlive, false);
    assertEmpty(gpu);
});
await test("GPU gather chunk boundaries, duplicates and order; invalid IDs rejected", () => {
    const a = {start: 0, rows: 2}, b = {start: 2, rows: 2};
    const groups = groupEmbeddingChunks([a, b], [3, 0, 2, 0, 3]);
    assert.deepEqual(groups.get(b), [1, 0, 0, 2, 1, 4]);
    assert.deepEqual(groups.get(a), [0, 1, 0, 3]);
    for (const id of [-1, 4, 0.5, NaN]) assert.throws(() => groupEmbeddingChunks([a, b], [id]), /Invalid token/);
});
await test("actual model gather path uses resident head, no embedding file read, releases output on dispose", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu, {embeddingGather: true});
    await model.load();
    model.headReader.embeddingRows = () => {throw new Error("unexpected CPU read");};
    assert.equal(model.precisionSummary().embeddingGather, true);
    assert.equal((await model.greedy([2, 3, 4], 0, {compact: true})).nextTokenId, 17);
    assertOwned(model, gpu);
    model.dispose(); assertEmpty(gpu);
});
await test("BF16 gather path has no embedding range read after load", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu, {embeddingGather: true, bf16Head: true});
    await model.load();
    model.reader.bf16Rows = () => {throw new Error("unexpected CPU read");};
    const result = await model.inputBuffers([0, 7, 0]);
    assert.equal(result.embed.size, 3 * 1536 * 2);
    result.embed.destroy(); result.ple.destroy();
    assertOwned(model, gpu); model.dispose(); assertEmpty(gpu);
});
for (const [op, label] of [["createBuffer", "token-embed-gather"], ["createBuffer", "embedding-gather-indices"],
    ["write", "embedding-gather-indices"], ["bind", null], ["dispatch", null], ["finish", null], ["submit", null]]) {
    await test(`GPU gather failure ${op}/${label}: no orphan and resident buffers preserved`, async () => {
        const gpu = fakeGPU();
        const resident = [gpu.createBuffer({size: 1536, label: "packed"}), gpu.createBuffer({size: 96, label: "scales"})];
        const chunks = [{start: 0, rows: 1, packed: resident[0], scales: resident[1]}];
        const pipe = await prepareEmbeddingGather(gpu, 8, true);
        failOnce(gpu, (key, value) => key === op && (label === null || value === label));
        assert.throws(() => gatherEmbeddingRows(gpu, pipe, chunks, [0, 0], 8, true), /injected GPU failure/);
        assert.deepEqual([...gpu.live], resident);
        resident.forEach(b => b.destroy()); assertEmpty(gpu);
    });
}
await test("GPU gather success + terminal PLE error frees gathered buffer", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu, {embeddingGather: true});
    await model.load();
    model.reader.pleRowsToGpu = async () => {throw err;};
    await assert.rejects(model.inputBuffers([0, 1]), /injected GPU failure/);
    assertOwned(model, gpu); model.dispose(); assertEmpty(gpu);
});
await test("GPU gather terminal error + successful PLE frees both", async () => {
    const gpu = fakeGPU(), model = makeModel(gpu, {embeddingGather: true});
    await model.load();
    failOnce(gpu, (op, label) => op === "createBuffer" && label === "embedding-gather-indices");
    await assert.rejects(model.inputBuffers([0, 1]), /injected GPU failure/);
    assertOwned(model, gpu); model.dispose(); assertEmpty(gpu);
});
console.log(`PASS ${passed} reliability cases (production JS; simulated GPU/HTTP, no real WGSL execution).`);
