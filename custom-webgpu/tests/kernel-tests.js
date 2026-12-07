import {
    GPUOps, GPUW4Linear, W4PleValidationBundle, uploadF16, uploadF32,
    uploadU32, uploadBytes, readF16, readF32, validateShaders,
} from "../gpu-runtime.js";
import { KVCache } from "../gemma4-webgpu.js";
import { float32ToHalfBits, halfBitsToFloat32 } from "../half.js";

const roundHalf = x => halfBitsToFloat32(float32ToHalfBits(x));
const gelu = x => 0.5 * x * (1 + Math.tanh(Math.max(-10, Math.min(10, 0.7978845608028654 * (x + 0.044715 * x ** 3)))));

function metrics(actual, expected, tolerance) {
    if (actual.length !== expected.length) throw new Error("Unexpected result length");
    let maxAbs = 0;
    let sum = 0;
    let nonfinite = 0;
    for (let i = 0; i < actual.length; i++) {
        if (!Number.isFinite(actual[i])) {
            nonfinite++;
            continue;
        }
        const error = Math.abs(actual[i] - expected[i]);
        maxAbs = Math.max(maxAbs, error);
        sum += error * error;
    }
    return {
        count: actual.length, maxAbs, rmse: Math.sqrt(sum / actual.length),
        nonfinite, tolerance, pass: nonfinite === 0 && maxAbs <= tolerance,
    };
}

function bf16Words(values) {
    const bits = new Uint16Array(Math.ceil(values.length / 2) * 2);
    const scratch = new DataView(new ArrayBuffer(4));
    for (let i = 0; i < values.length; i++) {
        scratch.setFloat32(0, values[i], true);
        bits[i] = scratch.getUint32(0, true) >>> 16;
    }
    return new Uint8Array(bits.buffer);
}

function expectedAttention(q, k, v, { rows, heads, hd, keylen, pos, sliding, window }, roundOutput = roundHalf) {
    const output = [];
    for (let r = 0; r < rows; r++) {
        for (let h = 0; h < heads; h++) {
            const score = Array.from({ length: keylen }, (_, j) => {
                if (j > pos + r || (sliding && j + window <= pos + r)) return -Infinity;
                let sum = 0;
                for (let d = 0; d < hd; d++) sum += q[(r * heads + h) * hd + d] * k[j * hd + d];
                return sum;
            });
            const mx = Math.max(...score);
            const exp = score.map(x => Math.exp(x - mx));
            const den = exp.reduce((a, b) => a + b, 0);
            for (let d = 0; d < hd; d++) {
                output.push(roundOutput(exp.reduce((sum, a, j) => sum + a / den * v[j * hd + d], 0)));
            }
        }
    }
    return output;
}

export async function runKernelTests(device, accumulation, record = () => {}, activationDtype = "fp16") {
    const half = activationDtype === "fp16" ? roundHalf : Math.fround;
    const activationBytes = activationDtype === "fp16" ? 2 : 4;
    const U = GPUBufferUsage;
    const results = [];
    const add = result => { results.push(result); record(result); };
    const compiled = await validateShaders(device, accumulation, accumulation, activationDtype, activationDtype);
    const errors = compiled.flatMap(item => item.messages.filter(m => m.type === "error")
        .map(m => ({ shader: item.name, ...m })));
    add({ name: "WGSL compilation", pass: errors.length === 0, shaders: compiled.length, errors });
    if (errors.length) return results;

    const ops = new GPUOps(device, { activationDtype, accumulation });
    const aggressive = accumulation === "fp16";
    let resources = [];
    let encoder;
    const own = b => { resources.push(b); return b; };
    const activation = (data, name) => own(activationDtype === "fp16"
        ? uploadF16(device, data, U.STORAGE | U.COPY_SRC, name)
        : uploadF32(device, Float32Array.from(data), U.STORAGE | U.COPY_SRC, name));
    const f32 = (data, name) => own(uploadF32(device, Float32Array.from(data), U.STORAGE | U.COPY_SRC, name));
    const read = async (out, n, dtype = activationDtype) => {
        device.queue.submit([encoder.finish()]);
        return (dtype === "fp32" ? readF32 : readF16)(device, out, n);
    };
    async function test(name, fn) {
        resources = [];
        encoder = device.createCommandEncoder();
        device.pushErrorScope("validation");
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("internal");
        let result;
        try {
            result = await fn();
        } catch (error) {
            result = { pass: false, error: String(error.stack || error) };
        } finally {
            for (const b of new Set(resources)) b.destroy();
            const gpuErrors = [];
            for (let i = 0; i < 3; i++) {
                try {
                    const error = await device.popErrorScope();
                    if (error) gpuErrors.push(error.message);
                } catch (error) {
                    gpuErrors.push(String(error));
                }
            }
            if (gpuErrors.length) result = { ...result, pass: false, gpuErrors };
        }
        add({ name, ...result });
    }
    try {
        await test(`${activationDtype} upload/readback, odd count and ties`, async () => {
            const values = [1, -2.5, 65504, 2 ** -14, 2 ** -24, 1 + 2 ** -11, 1 + 3 * 2 ** -11];
            const input = activation(values, "half-fixture");
            const output = await read(input, values.length);
            const expectedSize = Math.max(4, Math.ceil(values.length * activationBytes / 4) * 4);
            const result = metrics(output, values.map(half), 0);
            return { ...result, size: input.size, expectedSize, pass: result.pass && input.size === expectedSize };
        });
        await test("INT4 packed projection", async () => {
            const x = Array.from({ length: 32 }, (_, i) => (i % 8 - 4) / 8);
            const q = Array.from({ length: 64 }, (_, i) => (i * 3 % 16) - 8);
            const words = new Uint32Array(8);
            for (let i = 0; i < q.length; i++) words[i >> 3] |= (q[i] + 8) << ((i & 7) * 4);
            const packed = own(uploadU32(device, words, U.STORAGE));
            const scales = own(uploadBytes(device, bf16Words([0.125, 0.25]), U.STORAGE));
            const linear = new GPUW4Linear(device, "test-w4", 32, 2, 32, packed, scales);
            const out = own(ops.w4(encoder, linear, activation(x), 1, resources));
            const expected = [0.125, 0.25].map((s, row) => half(x.reduce((sum, a, i) => sum + a * q[row * 32 + i] * s, 0)));
            return metrics(await read(out, 2), expected, 0.002);
        });
        for (const scaled of [false, true]) {
            await test(`RMSNorm (300^2 overflow guard; scale=${scaled})`, async () => {
                const x = [300, -280, 1, 0.125];
                const sc = [1, 0.5, 2, -1];
                const inv = 1 / Math.sqrt(x.reduce((sum, a) => sum + a * a, 0) / x.length + 1e-6);
                const out = own(ops.rms(encoder, activation(x), 1, x.length, scaled ? f32(sc) : null, resources));
                const expected = x.map((a, i) => half(a * inv * (scaled ? sc[i] : 1)));
                return metrics(await read(out, x.length), expected, 0.002);
            });
        }
        await test("residual addition and scaled addition", async () => {
            const a = [1, -2, 3.5, -4];
            const b = [2, 1, -1.5, 8];
            const first = own(ops.addScale(encoder, activation(a), activation(b), 4, 1, resources));
            const second = own(ops.addScale(encoder, first, activation(b), 4, 0.5, resources));
            return metrics(await read(second, 4), a.map((v, i) => half((half(v + b[i]) + b[i]) * 0.5)), 0);
        });
        await test("embedding scale", async () => {
            const a = [0.125, -0.25, 1, 2];
            const out = own(ops.scale(encoder, activation(a), a.length, Math.sqrt(1536), resources));
            return metrics(await read(out, a.length), a.map(v => half(v * Math.sqrt(1536))), 0.01);
        });
        await test("GELU / gate, large finite input", async () => {
            const a = [-300, -2, 0.125, 2, 300];
            const b = [0.5, 1, -2, 3, 0.5];
            const out = own(ops.geluMul(encoder, activation(a), activation(b), a.length, resources));
            return metrics(await read(out, a.length), a.map((v, i) => half(gelu(v) * b[i])), 0.01);
        });
        for (const [prop, base] of [[1, 10000], [0.25, 1000000]]) {
            await test(`QK normalization + RoPE (position 4097, fraction ${prop})`, async () => {
                const x = [1, 2, 0.5, -1, 3, -2, -0.5, 0.25];
                const scales = [1, 0.5, 1, 0.25, 0.5, 1, 2, 0.5];
                const inv = 1 / Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length + 1e-6);
                const normalized = x.map((v, i) => v * inv * scales[i]);
                const expected = normalized.map((v, i) => {
                    const d = i % 4;
                    const theta = d < prop * 4 ? 4097 / base ** (2 * d / 8) : 0;
                    const mate = normalized[(i + 4) % 8];
                    return half(v * Math.cos(theta) + (i < 4 ? -1 : 1) * mate * Math.sin(theta));
                });
                const out = own(ops.normRope(encoder, activation(x), 1, 1, 8, 4097, f32(scales), prop, base, resources));
                return metrics(await read(out, x.length), expected, 0.005);
            });
        }
        for (const sliding of [false, true]) {
            await test(`QK / mask / Softmax / AV (sliding=${sliding})`, async () => {
                const args = { rows: 2, heads: 2, hd: 4, keylen: 5, pos: 3, sliding, window: 2 };
                const q = Array.from({ length: 16 }, (_, i) => (i % 7 - 3) / 4);
                const k = Array.from({ length: 20 }, (_, i) => (i % 5 - 2) / 4);
                const v = Array.from({ length: 20 }, (_, i) => (i % 9 - 4) / 2);
                const probes = [];
                const out = own(ops.attention(encoder, activation(q), activation(k), activation(v), args.rows, args.heads, args.hd, args.keylen, args.pos, sliding, args.window, resources, probes));
                const actual = await read(out, q.length);
                const result = metrics(actual, expectedAttention(q, k, v, args, half), aggressive ? 0.008 : 0.003);
                const [scores, probabilities] = await Promise.all(probes.map(p => readF32(device, p.buffer, p.count)));
                let maskedCorrect = true;
                let normalized = true;
                for (let row = 0; row < args.rows * args.heads; row++) {
                    const pos = args.pos + Math.floor(row / args.heads);
                    let sum = 0;
                    for (let j = 0; j < args.keylen; j++) {
                        const i = row * args.keylen + j;
                        if (j > pos || (sliding && j + args.window <= pos)) {
                            maskedCorrect &&= probabilities[i] === 0 && scores[i] < -1e29;
                        }
                        sum += probabilities[i];
                    }
                    normalized &&= Math.abs(sum - 1) < 1e-5;
                }
                return { ...result, maskedCorrect, normalized, pass: result.pass && maskedCorrect && normalized };
            });
        }
        // The new cache formats are tested with the production FP32 attention accumulator.
        if (activationDtype === "fp16" && !aggressive) for (const dtype of ["fp32", "int8"]) {
            const compiled = await validateShaders(device, "fp32", "fp32", dtype);
            const errors = compiled.flatMap(item => item.messages.filter(m => m.type === "error")
                .map(m => ({ shader: item.name, ...m })));
            add({ name: `${dtype} KV shader compilation`, pass: errors.length === 0, errors });
            if (errors.length) continue;
            const cacheOps = new GPUOps(device, { activationDtype: "fp16", kvCacheDtype: dtype });
            try {
                for (const sliding of [false, true]) await test(`${dtype} KV append / attention (sliding=${sliding})`, async () => {
                    const args = { rows: 2, heads: 2, hd: 8, keylen: 5, pos: 3, sliding, window: 2 };
                    const q = Array.from({ length: 32 }, (_, i) => half((i % 11 - 5) / 8));
                    const k = Array.from({ length: 40 }, (_, i) => i < 8 ? 0 : half((i % 13 - 6) / 8));
                    const v = Array.from({ length: 40 }, (_, i) => i >= 32 ? 0 : half((i % 15 - 7) / 4));
                    const cache = new KVCache(device, args.hd, 6, "cache-format-test", dtype);
                    async function readCacheValues(buffer, scaleBuffer, source) {
                        if (dtype === "fp32") return { values: await readF32(device, buffer, source.length), valid: true };
                        const words = new Uint32Array((await readF32(device, buffer, source.length / 4)).buffer);
                        const scales = await readF32(device, scaleBuffer, args.keylen);
                        let valid = true;
                        const values = source.map((value, i) => {
                            const row = Math.floor(i / args.hd);
                            const bits = (words[i >>> 2] >>> ((i & 3) * 8)) & 255;
                            const q = bits >= 128 ? bits - 256 : bits;
                            const start = row * args.hd;
                            const max = Math.max(...source.slice(start, start + args.hd).map(Math.abs));
                            const expectedScale = max ? max / 127 : 1;
                            const scale = scales[row];
                            const restored = Math.fround(q * scale);
                            valid &&= Number.isFinite(scale) && Math.abs(scale - expectedScale) < 1e-6
                                && q >= -127 && Math.abs(restored - value) <= scale / 2 + 1e-6;
                            return restored;
                        });
                        return { values, valid };
                    }
                    try {
                        cache.append(encoder, activation(k.slice(0, 24)), activation(v.slice(0, 24)), 3, 0, cacheOps, resources);
                        cache.append(encoder, activation(k.slice(24)), activation(v.slice(24)), 2, 3, cacheOps, resources);
                        const probes = [];
                        const out = own(cacheOps.attention(encoder, activation(q), cache.k, cache.v, args.rows, args.heads, args.hd,
                            args.keylen, args.pos, sliding, args.window, resources, probes, cache));
                        const actual = await read(out, q.length);
                        const kRead = await readCacheValues(cache.k, cache.kScale, k);
                        const vRead = await readCacheValues(cache.v, cache.vScale, v);
                        const expected = expectedAttention(q, kRead.values, vRead.values, args);
                        const storageOK = kRead.valid && vRead.valid && (dtype !== "fp32" || (metrics(kRead.values, k, 0).pass && metrics(vRead.values, v, 0).pass));
                        const result = metrics(actual, expected, 0.005);
                        const allocated = 2 * 6 * (args.hd * (dtype === "int8" ? 1 : 4) + (dtype === "int8" ? 4 : 0));
                        const [scores, probabilities] = await Promise.all(probes.map(p => readF32(device, p.buffer, p.count)));
                        let maskOK = true;
                        for (let row = 0; row < args.rows * args.heads; row++) {
                            const pos = args.pos + Math.floor(row / args.heads);
                            for (let j = 0; j < args.keylen; j++) {
                                if (j > pos || (sliding && j + args.window <= pos)) {
                                    const i = row * args.keylen + j;
                                    maskOK &&= scores[i] < -1e29 && probabilities[i] === 0;
                                }
                            }
                        }
                        return { ...result, storageOK, maskOK, allocated: cache.allocatedBytes, expectedAllocated: allocated,
                            pass: result.pass && storageOK && maskOK && cache.length === 5 && cache.allocatedBytes === allocated };
                    } finally { cache.dispose(); }
                });
            } finally { cacheOps.dispose(); }
        }
        await test(`${activationDtype} KV buffer allocation, multi-append and offsets`, async () => {
            const cache = new KVCache(device, 4, 6, "test-cache", activationDtype);
            try {
                const a = [1, 2, 3, 4, 5, 6, 7, 8];
                const b = [9, 10, 11, 12];
                cache.append(encoder, activation(a), activation(a.map(x => -x)), 2, 0);
                cache.append(encoder, activation(b), activation(b.map(x => -x)), 1, 2);
                const actual = await read(cache.k, 12);
                const value = await (activationDtype === "fp16" ? readF16 : readF32)(device, cache.v, 12);
                const kCheck = metrics(actual, [...a, ...b], 0);
                const vCheck = metrics(value, [...a, ...b].map(x => -x), 0);
                const size = cache.k.size + cache.v.size;
                const expectedSize = 2 * 4 * 6 * activationBytes;
                return { kCheck, vCheck, size, expectedSize, length: cache.length,
                    pass: kCheck.pass && vCheck.pass && size === expectedSize && cache.length === 3 };
            } finally {
                cache.dispose();
            }
        });
        await test(`W4 PLE signed-nibble dequant directly to ${activationDtype}`, async () => {
            const width = 32;
            const values = Array.from({ length: width }, (_, i) => (i % 16) - 8);
            const bytes = new Uint8Array(width / 2);
            values.forEach((v, i) => { bytes[i >> 1] |= (v & 15) << ((i & 1) * 4); });
            const bundle = new W4PleValidationBundle({ token_ids: [0], width, group_size: 32, packed_row_bytes: 16, scale_row_bytes: 2 }, null, null);
            // The real PLE shape has an even number of BF16 scales. Pad this tiny one-group fixture to a u32.
            const out = own(bundle._dequantRowsToGpu(device, 1, bytes, bf16Words([0.125]), activationDtype));
            const result = metrics(await (activationDtype === "fp16" ? readF16 : readF32)(device, out, width), values.map(v => half(v * 0.125)), 0);
            return { ...result, size: out.size, pass: result.pass && out.size === width * activationBytes };
        });
        await test("PLE mix and layer-specific gate", async () => {
            const width = 256;
            const layers = 35;
            const proj = Array.from({ length: layers * width }, (_, i) => (i % 8 - 3) / 4);
            const token = Array.from({ length: layers * width }, (_, i) => (Math.floor(i / width) % 4 - 2) / 32);
            const gate = Array.from({ length: width }, (_, i) => (i % 8 - 4) / 4);
            const scales = new Array(width).fill(1);
            const mix = own(ops.pleMix(encoder, activation(proj), f32(scales), activation(token), 1, resources));
            const layer = 17;
            const out = own(ops.geluPle(encoder, activation(gate), mix, 1, layer, resources));
            const seg = proj.slice(layer * width, (layer + 1) * width);
            const inv = 1 / Math.sqrt(seg.reduce((sum, x) => sum + x * x, 0) / width + 1e-6);
            const expected = seg.map((x, i) => half(gelu(gate[i]) * half((x * inv + token[layer * width + i] * 16) / Math.sqrt(2))));
            return metrics(await read(out, width), expected, 0.004);
        });
        await test("unchanged BF16 tied head, FP32 output", async () => {
            const x = new Array(1536).fill(0.125);
            const weight = Array.from({ length: 3072 }, (_, i) => i < 1536 ? 0.25 : -0.125);
            const packed = own(uploadBytes(device, bf16Words(weight), U.STORAGE));
            const out = own(ops.emptyF32(2, "test-logits"));
            ops.headChunk(encoder, activation(x), packed, out, 0, 2, resources);
            const expected = [48, -24].map(v => Math.tanh(v / 30) * 30);
            return metrics(await read(out, 2, "fp32"), expected, 0.0001);
        });
    } finally {
        ops.dispose();
    }
    return results;
}
