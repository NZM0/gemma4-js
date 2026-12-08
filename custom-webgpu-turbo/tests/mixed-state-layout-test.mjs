import assert from "node:assert/strict";
import fs from "node:fs";

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, MAP_READ: 16 };
const root = new URL("./", import.meta.url);
const { kvRowBytes, kvPackShader, packedAttentionShader, validateKVPrecision } = await import(new URL("../kv-precision.js", root));
const { KVCache } = await import(new URL("../gemma4-webgpu.js", root));
const { cacheBytes, InferenceStates, CacheBudgetError } = await import(new URL("../inference-state.js", root));

class Buffer {
    constructor(size) { this.size = size; this.data = new Uint8Array(size); this.destroyed = false; }
    destroy() { this.destroyed = true; }
}
const device = { createBuffer: ({size}) => new Buffer(size) };
const encoder = {
    copyBufferToBuffer(src, from, dst, to, bytes) {
        assert.ok(!src.destroyed && !dst.destroyed);
        assert.ok(from + bytes <= src.size && to + bytes <= dst.size);
        assert.equal(from % 4, 0);
        assert.equal(to % 4, 0);
        assert.equal(bytes % 4, 0);
        dst.data.set(src.data.slice(from, from + bytes), to);
    }
};
function rowPattern(row, byte) { return (row * 13 + byte * 7) & 255; }
const mockOps = {
    packCacheRows(enc, src, dst, rows, hd, capacity, start, dtype) {
        const rowBytes = kvRowBytes(hd, dtype);
        assert.equal(dst.size, capacity * rowBytes);
        for (let r = 0; r < rows; r += 1) {
            const base = (start + r) % capacity * rowBytes;
            // Distinct byte patterns test metadata and byte-layout operations only,
            // not the GPU quantizer itself. The device test tests actual quantization.
            for (let i = 0; i < rowBytes; i += 1) dst.data[base + i] = rowPattern(start + r, i);
        }
    }
};
function append(cache, start, rows) {
    const k = new Buffer(rows * cache.headDim * 4);
    const v = new Buffer(k.size);
    const stride = cache.rowBytes;
    if (cache.dtype === "fp32" || cache.dtype === "native-fp16") {
        for (let r = 0; r < rows; r += 1) {
            for (let i = 0; i < stride; i += 1) k.data[r * stride + i] = v.data[r * stride + i] = rowPattern(start + r, i);
        }
    }
    const garbage = [];
    cache.append(encoder, k, v, rows, start, garbage, {...mockOps, nativeHalf: cache.dtype === "native-fp16"});
    garbage.forEach(b => b.destroy());
}
function check(cache) {
    for (let r = cache.oldest; r < cache.length; r += 1) {
        const base = r % cache.capacity * cache.rowBytes;
        for (let i = 0; i < cache.rowBytes; i += 1) {
            assert.equal(cache.k.data[base + i], rowPattern(r, i));
            assert.equal(cache.v.data[base + i], rowPattern(r, i));
        }
    }
}
assert.equal(kvRowBytes(256, "fp32"), 1024);
assert.equal(kvRowBytes(256, "native-fp16"), 512);
assert.equal(kvRowBytes(256, "int8"), 260);
assert.equal(kvRowBytes(512, "int8"), 516);
assert.throws(() => validateKVPrecision("fp16", "int8-qk"));
assert.throws(() => validateKVPrecision("fp32", "int8-qk-av"));
assert.throws(() => validateKVPrecision("int4", "fp32"));
for (const dtype of ["fp32", "native-fp16", "int8"]) {
    for (const [hd, sliding] of [[256, true], [512, false]]) {
        const capacity = sliding ? 543 : 32;
        const cache = new KVCache(device, hd, 1024, "mock", sliding, capacity, dtype);
        const count = 550;
        for (let i = 0; i < count; i += 32) append(cache, i, Math.min(count-i,32));
        assert.equal(cache.capacity, sliding ? 543 : 1024);
        assert.equal(cache.oldest, sliding ? 7 : 0);
        assert.equal(cacheBytes([cache]), cache.k.size + cache.v.size);
        check(cache);
        const clone = cache.emptyClone();
        assert.equal(clone.dtype, dtype);
        assert.equal(cache.copyTo(encoder, clone), (count-cache.oldest)*cache.rowBytes*2);
        check(clone);
        assert.ok(clone.canRewind(547));
        if (sliding) assert.ok(!clone.canRewind(10));
        clone.rewind(547);
        append(clone,547,3);
        check(clone);
        assert.deepEqual(clone.k.data, cache.k.data);
        assert.deepEqual(clone.v.data, cache.v.data);
        const wrong = new KVCache(device, hd, 1024, "wrong", sliding, cache.capacity, dtype === "fp32" ? "int8" : "fp32");
        assert.throws(() => cache.copyTo(encoder, wrong), /Incompatible/);
        wrong.dispose();
        const states = new InferenceStates({}, () => {});
        states.active.caches = [cache];
        const needed = cacheBytes([cache]);
        states.setBudget(needed);
        assert.throws(() => states.ensureBudget(4), CacheBudgetError);
        assert.equal(states.bytes(), needed);
        clone.dispose();
        states.dispose();
    }
    console.log(`PASS layout, growth, ring, clone, rewind, budget: ${dtype}`);
}
const runtime = fs.readFileSync(new URL("../gpu-runtime.js",root),"utf8");
const reference = runtime.match(/const ONLINE_ATTN_SHADER = \/\* wgsl \*\/`([\s\S]*?)`;/)[1];
assert.equal(packedAttentionShader(reference,"fp32","fp32"),reference);
const shader = packedAttentionShader(reference, "int8", "fp32");
assert.ok(shader.includes("var<storage,read> k:array<u32>"));
assert.ok(!shader.includes("k[kb+d]"));
assert.ok(!shader.includes("v[((base+t)%p.capacity)*p.hd+d]"));
assert.ok(shader.includes("exp(scores[j]-m)"));
assert.ok(shader.includes("y[qb+d]=accum[j]/state[1]"));
assert.ok(shader.includes("var<storage,read_write> y:array<f32>"));
assert.ok(kvPackShader("int8").includes("dstRow"));
assert.throws(() => validateKVPrecision("int8", "int8-qk-av"));
assert.throws(() => validateKVPrecision("fp16", "fp32"));
assert.throws(() => kvPackShader("fp16"));
console.log("PASS source generation: INT8 KV / FP32 attention; retired paths rejected");
console.log("Host tests passed. WGSL compilation and numerical GPU tests require WebGPU.");
