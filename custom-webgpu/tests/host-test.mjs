// Host-only regression: no WGSL compilation or execution is implied.
import assert from "node:assert/strict";
import { float32ToHalfBits, halfBitsToFloat32 } from "../half.js";

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };

const native = await import("../gpu-runtime.js");
const { KVCache } = await import("../gemma4-webgpu.js");

let checked = 0;
for (let bits = 0; bits < 65536; bits++) {
    const value = halfBitsToFloat32(bits);
    const result = float32ToHalfBits(value);
    if (Number.isNaN(value)) {
        assert.equal(result & 0x7c00, 0x7c00);
        assert.notEqual(result & 1023, 0);
    } else {
        assert.equal(result, bits, `roundtrip 0x${bits.toString(16)}`);
    }
    checked++;
}
for (const [v, bits] of [[1 + 2 ** -11, 0x3c00], [1 + 3 * 2 ** -11, 0x3c02], [2 ** -25, 0], [3 * 2 ** -25, 2], [65504, 0x7bff], [65520, 0x7c00], [-0, 0x8000]]) {
    assert.equal(float32ToHalfBits(v), bits);
}
console.log(`PASS binary16: ${checked} exhaustive bit-pattern roundtrips + boundary/tie tests`);

class MockBuffer {
    constructor({ size, usage, label = "" }) {
        assert(size >= 4 && size % 4 === 0);
        this.size = size;
        this.usage = usage;
        this.label = label;
        this.data = new Uint8Array(size);
        this.mapState = "unmapped";
        this.destroyed = false;
    }
    destroy() { this.destroyed = true; }
    async mapAsync() { assert(!this.destroyed); this.mapState = "mapped"; }
    getMappedRange() { return this.data.buffer; }
    unmap() { this.mapState = "unmapped"; }
}
class MockDevice {
    constructor() {
        this.features = new Set(["shader-f16"]);
        this.dispatches = 0;
        this.queue = {
            writeBuffer: (dst, offset, src, sourceOffset = 0, length = src.byteLength - sourceOffset) => {
                assert(offset % 4 === 0 && length % 4 === 0);
                assert(offset + length <= dst.size);
                dst.data.set(new Uint8Array(src, sourceOffset, length), offset);
            },
            submit: commands => commands.flat().forEach(fn => fn()),
        };
    }
    createBuffer(options) { return new MockBuffer(options); }
    createShaderModule(options) { return options; }
    createComputePipeline(options) { return { ...options, getBindGroupLayout: () => ({}) }; }
    createBindGroup(options) {
        for (const { resource } of options.entries) assert(!resource.buffer.destroyed);
        return options;
    }
    createCommandEncoder() {
        const commands = [];
        return {
            copyBufferToBuffer: (source, a, target, b, n) => {
                assert(a % 4 === 0 && b % 4 === 0 && n % 4 === 0);
                assert(a + n <= source.size && b + n <= target.size);
                assert(source.usage & GPUBufferUsage.COPY_SRC);
                assert(target.usage & GPUBufferUsage.COPY_DST);
                commands.push(() => target.data.set(source.data.subarray(a, a + n), b));
            },
            beginComputePass: () => ({
                setPipeline() {}, setBindGroup() {}, dispatchWorkgroups: n => { assert(n > 0); this.dispatches++; }, end() {},
            }),
            finish: () => commands,
        };
    }
}
const device = new MockDevice();
const U = GPUBufferUsage;
const upload = (values) => native.uploadF16(device, values, U.STORAGE | U.COPY_SRC);
const odd = upload([1, -2, 2 ** -24]);
assert.equal(odd.size, 8);
assert.deepEqual(Array.from(await native.readF16(device, odd, 3)), [1, -2, 2 ** -24]);
assert.throws(() => upload([65536]), /overflow/);
assert.throws(() => upload([NaN]), /non-finite/);
console.log("PASS upload/readback layout, 4-byte padding, overflow detection");

const cache = new KVCache(device, 4, 6, "test");
const encoder = device.createCommandEncoder();
cache.append(encoder, upload([1,2,3,4,5,6,7,8]), upload([-1,-2,-3,-4,-5,-6,-7,-8]), 2, 0);
cache.append(encoder, upload([9,10,11,12]), upload([-9,-10,-11,-12]), 1, 2);
device.queue.submit([encoder.finish()]);
assert.equal(cache.k.size + cache.v.size, 96);
assert.equal(cache.length, 3);
assert.deepEqual(Array.from(await native.readF16(device, cache.k, 12)), Array.from({length:12}, (_, i) => i+1));
assert.deepEqual(Array.from(await native.readF16(device, cache.v, 12)), Array.from({length:12}, (_, i) => -i-1));
assert.throws(() => cache.append(device.createCommandEncoder(), odd, odd, 1, 0), /position/);
assert.throws(() => cache.append(device.createCommandEncoder(), odd, odd, 4, 3), /capacity/);
cache.dispose();
console.log("PASS FP16 KV allocation (half FP32 size), copy offsets, append and capacity guards");

for (const mode of ["fp32", "fp16"]) {
    const shaders = native.shaderSources(mode);
    assert.equal(Object.keys(shaders).length, 12);
    for (const key of ["w4", "qk", "aout"]) {
        assert(shaders[key].includes("enable f16;"));
        assert.equal(shaders[key].includes("var acc: f16"), mode === "fp16");
    }
    assert(shaders.qk.includes("logits:array<f32>"));
    assert(shaders.qk.includes("logits[i]=-1e30"));
    assert(shaders.softmax.includes("x:array<f32>"));
    assert(shaders.aout.includes("probs:array<f32>"));
    assert(shaders.head.includes("w:array<u32>"));
    assert(shaders.head.includes("out:array<f32>"));
    const ops = new native.GPUOps(device, { activationDtype: "fp16", accumulation: mode });
    const e = device.createCommandEncoder();
    const garbage = [];
    const f16 = ops.emptyF16(128);
    const f32 = ops.emptyF32(128);
    assert.equal(f16.size, 256);
    assert.equal(f32.size, 512);
    const packed = native.uploadU32(device, new Uint32Array(16), U.STORAGE);
    const scales = native.uploadU32(device, new Uint32Array(2), U.STORAGE);
    const linear = new native.GPUW4Linear(device, "fixture", 32, 4, 32, packed, scales);
    assert.equal(ops.w4(e, linear, f16, 2, garbage).size, 16);
    assert.equal(ops.rms(e, f16, 2, 4, null, garbage).size, 16);
    assert.equal(ops.scale(e, f16, 8, 1, garbage).size, 16);
    assert.equal(ops.addScale(e, f16, f16, 8, 1, garbage).size, 16);
    assert.equal(ops.geluMul(e, f16, f16, 8, garbage).size, 16);
    assert.equal(ops.geluPle(e, f16, f16, 1, 0, garbage).size, 512);
    assert.equal(ops.normRope(e, f16, 2, 2, 4, 0, f32, 1, 10000, garbage).size, 32);
    const probes = [];
    assert.equal(ops.attention(e, f16, f16, f16, 2, 2, 4, 5, 3, true, 2, garbage, probes).size, 32);
    assert.equal(probes.length, 2);
    for (const p of probes) assert.equal(p.buffer.size, 80);
    assert.equal(ops.pleMix(e, f16, f32, f16, 1, garbage).size, 17920);
    ops.headChunk(e, f16, packed, f32, 0, 4, garbage);
    for (const b of garbage) b.destroy();
    ops.dispose();
    console.log(`PASS ${mode}: native shader declarations, all GPUOps dispatch/buffer layout checks`);
}
assert.throws(() => new native.GPUOps({ features: new Set() }, { activationDtype: "fp16" }), /shader-f16/);
console.log(`PASS feature guard; ${device.dispatches} mocked dispatches (no GPU arithmetic executed)`);

const { presets, validatePrecision } = await import("../precision-config.js");
for (const precision of Object.values(presets)) assert.deepEqual(validatePrecision(precision), precision);
assert.throws(() => validatePrecision({ ...presets.original, kvCacheDtype: "int8" }), /Original FP32/);
for (const kvCacheDtype of ["fp32", "fp16", "int8"]) {
    for (const accumulation of ["fp32", "fp16"]) {
        for (const attentionAccumulation of ["fp32", "fp16"]) {
            const shaders = native.shaderSources(accumulation, attentionAccumulation, kvCacheDtype);
            assert.equal(shaders.w4.includes("var acc: f16"), accumulation === "fp16");
            assert.equal(shaders.qk.includes("var acc: f16"), attentionAccumulation === "fp16");
            assert.equal(shaders.aout.includes("var acc: f16"), attentionAccumulation === "fp16");
            if (kvCacheDtype === "int8") {
                assert(shaders.qk.includes("k:array<u32>"));
                assert(shaders.aout.includes("v:array<u32>"));
                assert(shaders.qk.includes("cacheValue(kb + d)"));
                assert(shaders.aout.includes("cacheValue(k * p.hd + d)"));
            }
            const ops = new native.GPUOps(device, { activationDtype: "fp16", accumulation, attentionAccumulation, kvCacheDtype });
            const cache = new KVCache(device, 256, 640, "new-cache", kvCacheDtype);
            const elementBytes = { fp32: 4, fp16: 2, int8: 1 }[kvCacheDtype];
            assert.equal(cache.allocatedBytes, 2 * 640 * (256 * elementBytes + (kvCacheDtype === "int8" ? 4 : 0)));
            const garbage = [];
            const e = device.createCommandEncoder();
            const a = upload(new Float32Array(512));
            cache.append(e, a, a, 2, 0, ops, garbage);
            cache.append(e, a, a, 1, 2, ops, garbage);
            assert.equal(cache.usedBytes, 3 * (256 * elementBytes * 2 + (kvCacheDtype === "int8" ? 8 : 0)));
            assert.throws(() => cache.append(e, a, a, 1, 2, ops, garbage), /position/);
            const out = ops.attention(e, a, cache.k, cache.v, 1, 1, 256, 3, 2, true, 512, garbage, null, cache);
            assert.equal(out.size, 512);
            device.queue.submit([e.finish()]);
            garbage.forEach(b => b.destroy());
            a.destroy(); out.destroy(); cache.dispose(); ops.dispose();
        }
    }
}
console.log("PASS 12 FP16 precision combinations: shader source, cache size, append guards and host dispatch layout (not arithmetic)");


// The original constructor defaults must still support devices without shader-f16.
const fp32Device = new MockDevice();
fp32Device.features = new Set();
const fp32Sources = native.shaderSources("fp32", "fp32", "fp32", "fp32");
assert.equal(Object.keys(fp32Sources).length, 12);
for (const code of Object.values(fp32Sources)) assert(!/\bf16\b/.test(code));
assert.throws(() => native.shaderSources("fp16", "fp32", "fp32", "fp32"), /all-FP32/);
const fp32Ops = new native.GPUOps(fp32Device);
assert.equal(fp32Ops.activationBytes, 4);
assert.equal(fp32Ops.kvCacheDtype, "fp32");
const fp32Input = native.uploadF32(fp32Device, Float32Array.from([1,2,3,4,5,6,7,8]), U.STORAGE | U.COPY_SRC);
const fp32Cache = new KVCache(fp32Device, 4, 6, "fp32-cache", "fp32");
const e32 = fp32Device.createCommandEncoder();
const garbage32 = [];
fp32Cache.append(e32, fp32Input, fp32Input, 2, 0, fp32Ops, garbage32);
assert.equal(fp32Cache.allocatedBytes, 192);
const fp32Attention = fp32Ops.attention(e32, fp32Input, fp32Cache.k, fp32Cache.v, 2, 1, 4, 2, 0, true, 512, garbage32, null, fp32Cache);
assert.equal(fp32Attention.size, 32);
const fp32Packed = native.uploadU32(fp32Device, new Uint32Array(16), U.STORAGE);
const fp32Scales = native.uploadU32(fp32Device, new Uint32Array(2), U.STORAGE);
const fp32Linear = new native.GPUW4Linear(fp32Device, "fp32-fixture", 32, 4, 32, fp32Packed, fp32Scales);
const fp32Large = fp32Ops.emptyActivation(128);
const fp32Norm = fp32Ops.emptyF32(128);
assert.equal(fp32Large.size, 512);
assert.equal(fp32Ops.w4(e32, fp32Linear, fp32Large, 2, garbage32).size, 32);
assert.equal(fp32Ops.rms(e32, fp32Large, 2, 4, null, garbage32).size, 32);
assert.equal(fp32Ops.scale(e32, fp32Large, 8, 1, garbage32).size, 32);
assert.equal(fp32Ops.addScale(e32, fp32Large, fp32Large, 8, 1, garbage32).size, 32);
assert.equal(fp32Ops.geluMul(e32, fp32Large, fp32Large, 8, garbage32).size, 32);
assert.equal(fp32Ops.geluPle(e32, fp32Large, fp32Large, 1, 0, garbage32).size, 1024);
assert.equal(fp32Ops.normRope(e32, fp32Large, 2, 2, 4, 0, fp32Norm, 1, 10000, garbage32).size, 64);
assert.equal(fp32Ops.pleMix(e32, fp32Large, fp32Norm, fp32Large, 1, garbage32).size, 35840);
fp32Ops.headChunk(e32, fp32Large, fp32Packed, fp32Norm, 0, 4, garbage32);
fp32Device.queue.submit([e32.finish()]);
assert.deepEqual(Array.from(await native.readF32(fp32Device, fp32Cache.k, 8)), [1,2,3,4,5,6,7,8]);
const bundle = new native.W4PleValidationBundle({ token_ids: [0], width: 32, group_size: 32, packed_row_bytes: 16, scale_row_bytes: 2 }, null, null);
assert.equal(bundle._dequantRowsToGpu(device, 1, new Uint8Array(16), new Uint8Array(4), "fp16").size, 64);
assert.equal(bundle._dequantRowsToGpu(device, 1, new Uint8Array(16), new Uint8Array(4), "fp32").size, 128);
assert.notEqual(bundle._pipeline(device, "fp16"), bundle._pipeline(device, "fp32"));
assert.equal(bundle._pipeline(device, "fp16"), bundle._pipeline(device, "fp16"));
const { selectRuntime } = await import("../reference-runtime.js");
const originalRuntime = await selectRuntime(presets.original);
const mixedRuntime = await selectRuntime(presets.mixed);
assert.equal(originalRuntime.Gemma4WebGPU, mixedRuntime.Gemma4WebGPU);
assert.equal(originalRuntime.runtime, mixedRuntime.runtime);
assert.deepEqual(originalRuntime.requiredFeatures, []);
assert.deepEqual(mixedRuntime.requiredFeatures, ["shader-f16"]);
const oldApiModel = new originalRuntime.Gemma4WebGPU(fp32Device, {});
assert.equal(oldApiModel.activationDtype, "fp32");
assert.equal(oldApiModel.kvCacheDtype, "fp32");
oldApiModel.dispose();
for (const b of garbage32) b.destroy();
fp32Cache.dispose(); fp32Attention.destroy(); fp32Ops.dispose();
console.log("PASS unified FP32 without shader-f16, all shared dispatch layouts, same-dtype cache copy, dtype-specific PLE pipelines and legacy constructor defaults");
