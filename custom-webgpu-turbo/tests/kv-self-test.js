import { roundHalf } from "./half-round.js";
// Small GPU/CPU oracle test, independent of the model weights and game.
import { GPUOps, uploadF32, readF32 } from "../gpu-runtime.js";
import { KVCache } from "../gemma4-webgpu.js";
import { kvRowBytes } from "../kv-precision.js";
import { cacheBytes } from "../inference-state.js";

const MODES = [["fp32", "fp32"], ["int8", "fp32"]];

function assert(ok, message) {
    if (!ok) throw new Error(message);
}

function makeData(rows, hd, salt, magnitude) {
    const data = new Float32Array(rows * hd);
    let seed = salt;
    for (let i = 0; i < data.length; i += 1) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        data[i] = i < hd || Math.floor(i / hd) % 71 === 0 ? 0 : (seed / 4294967296 * 2 - 1) * magnitude;
    }
    return data;
}

function halfValue(word) {
    const sign = word & 0x8000 ? -1 : 1;
    const exponent = (word >>> 10) & 31;
    const fraction = word & 1023;
    if (exponent === 0) return sign * fraction * 2 ** -24;
    if (exponent === 31) return fraction ? NaN : sign * Infinity;
    return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

function decodeRows(words, hd, capacity, oldest, end, dtype, original) {
    const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
    const values = new Float32Array(end * hd);
    const ints = dtype === "int8" ? new Int8Array(end * hd) : null;
    const scales = dtype === "int8" ? new Float32Array(end) : null;
    const rowWords = kvRowBytes(hd, dtype) / 4;
    for (let row = oldest; row < end; row += 1) {
        const base = row % capacity * rowWords;
        let max = 0;
        for (let d = 0; d < hd; d += 1) max = Math.max(max, Math.abs(original[row * hd + d]));
        if (scales) {
            scales[row] = floats[base];
            assert(Math.abs(scales[row] - (max ? max / 127 : 1)) < 1e-6, "Incorrect INT8 scale");
        }
        for (let d = 0; d < hd; d += 1) {
            const i = row * hd + d;
            let tolerance = 0;
            if (dtype === "fp32") values[i] = floats[base + d];
            if (dtype === "native-fp16") {
                values[i] = halfValue((words[base + (d >> 1)] >>> (16 * (d & 1))) & 65535);
                tolerance = Math.abs(original[i]) * 0.0005 + 6e-8;
            }
            if (dtype === "int8") {
                const raw = (words[base + 1 + (d >> 2)] >>> (8 * (d & 3))) & 255;
                ints[i] = raw > 127 ? raw - 256 : raw;
                values[i] = ints[i] * scales[row];
                tolerance = scales[row] / 2 + 1e-6;
            }
            assert(Number.isFinite(values[i]) && Math.abs(values[i] - original[i]) <= tolerance, `Incorrect ${dtype} storage at row ${row}, channel ${d}`);
        }
    }
    return { values, ints, scales };
}

// Mirrors the online-softmax algorithm, but evaluates the sums independently
// on the CPU. The FP32 oracle also works with the original, unquantized K/V.
function cpuAttention(q, k, v, hd, heads, qrows, pos0, sliding, mode) {
    const result = new Float64Array(q.length);
    for (let row = 0; row < qrows; row += 1) {
        const pos = pos0 + row;
        const first = sliding ? Math.max(0, pos + 1 - 512) : 0;
        for (let h = 0; h < heads; h += 1) {
            const qb = (row * heads + h) * hd;
            const query = q.subarray(qb, qb + hd);
            const acc = new Float64Array(hd);
            let max = -Infinity;
            let norm = 0;
            for (let start = first; start <= pos; start += 64) {
                const count = Math.min(64, pos - start + 1);
                const scores = new Float64Array(count);
                for (let t = 0; t < count; t += 1) {
                    const key = start + t;
                    let score = 0;
                    for (let d = 0; d < hd; d += 1) {
                        score += query[d] * k.values[key * hd + d];
                    }
                    scores[t] = score;
                }
                const nextMax = Math.max(max, ...scores);
                const correction = Math.exp(max - nextMax);
                const weights = Array.from(scores, s => Math.exp(s - nextMax));
                norm = norm * correction + weights.reduce((sum, x) => sum + x, 0);
                max = nextMax;
                for (let d = 0; d < hd; d += 1) {
                    let sum = 0;
                    for (let t = 0; t < count; t += 1) {
                        const i = (start + t) * hd + d;
                        sum += weights[t] * v.values[i];
                    }
                    acc[d] = acc[d] * correction + sum;
                }
            }
            for (let d = 0; d < hd; d += 1) result[qb + d] = acc[d] / norm;
        }
    }
    return result;
}

function difference(a, b) {
    assert(a.length === b.length, "Output shape mismatch");
    let maxAbs = 0;
    let square = 0;
    for (let i = 0; i < a.length; i += 1) {
        assert(Number.isFinite(a[i]) && Number.isFinite(b[i]), "Non-finite attention output");
        const error = Math.abs(a[i] - b[i]);
        maxAbs = Math.max(maxAbs, error);
        square += error * error;
    }
    return { maxAbs, rmse: Math.sqrt(square / a.length) };
}

async function appendRows(device, ops, cache, k, v, offset, rows) {
    const hd = cache.headDim;
    const kb = ops.uploadActivation(device, k.subarray(offset * hd, (offset + rows) * hd), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const vb = ops.uploadActivation(device, v.subarray(offset * hd, (offset + rows) * hd), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const garbage = [];
    try {
        const enc = device.createCommandEncoder();
        cache.append(enc, kb, vb, rows, offset, garbage, ops);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
    } finally {
        ops.releaseAll(garbage);
        kb.destroy();
        vb.destroy();
    }
}

async function readWords(device, buffer) {
    const a = await readF32(device, buffer, buffer.size / 4);
    return new Uint32Array(a.buffer, a.byteOffset, a.length);
}

async function runCase(device, ops, dtype, mode, sliding) {
    const hd = sliding ? 256 : 512;
    const count = 550;
    const qrows = 3;
    const pos0 = count - qrows;
    const heads = 2;
    const k = makeData(count, hd, 123, 0.7);
    const v = makeData(count, hd, 456, 1.2);
    const q = makeData(qrows * heads, hd, 789, 0.24);
    const cache = new KVCache(device, hd, 1024, "kv-self-test", sliding, sliding ? 543 : 32, dtype);
    let clone;
    let qBuffer;
    let out;
    const garbage = [];
    try {
        for (let offset = 0; offset < count; offset += 32) {
            await appendRows(device, ops, cache, k, v, offset, Math.min(32, count - offset));
        }
        assert(cache.length === count, "Incorrect cache length");
        assert(cache.oldest === (sliding ? count - 543 : 0), "Incorrect ring oldest position");
        assert(cache.capacity === (sliding ? 543 : 1024), "Incorrect allocation growth");
        assert(cacheBytes([cache]) === cache.k.size + cache.v.size, "Incorrect cache accounting");
        clone = cache.emptyClone();
        const encoder = device.createCommandEncoder();
        const copied = cache.copyTo(encoder, clone);
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        assert(copied === (cache.length - cache.oldest) * cache.rowBytes * 2, "Incorrect clone byte count");
        assert(clone.length === cache.length && clone.oldest === cache.oldest, "Incorrect clone metadata");
        assert(clone.canRewind(pos0), "Safe rewind rejected");
        if (sliding) assert(!clone.canRewind(10), "Unsafe rewind accepted");
        clone.rewind(pos0);
        await appendRows(device, ops, clone, k, v, pos0, qrows);
        const [ck, cv, ok, ov] = await Promise.all([
            readWords(device, clone.k), readWords(device, clone.v),
            readWords(device, cache.k), readWords(device, cache.v)
        ]);
        assert(ck.every((word, i) => word === ok[i]) && cv.every((word, i) => word === ov[i]), "Clone/rewind changed the retained KV data");
        const decodedK = decodeRows(ck, hd, clone.capacity, clone.oldest, count, dtype, ops.nativeHalf ? k.map(roundHalf) : k);
        const decodedV = decodeRows(cv, hd, clone.capacity, clone.oldest, count, dtype, ops.nativeHalf ? v.map(roundHalf) : v);
        qBuffer = ops.uploadActivation(device, q);
        const attnEncoder = device.createCommandEncoder();
        out = ops.attention(attnEncoder, qBuffer, clone.k, clone.v, qrows, heads, hd, count, pos0, sliding, 512, garbage, dtype, mode);
        device.queue.submit([attnEncoder.finish()]);
        const actual = await ops.readActivation(device, out, q.length);
        const rawOracle = cpuAttention(ops.nativeHalf ? q.map(roundHalf) : q, decodedK, decodedV, hd, heads, qrows, pos0, sliding, mode);
        const oracle = ops.nativeHalf ? rawOracle.map(roundHalf) : rawOracle;
        const reference = cpuAttention(q, { values: k }, { values: v }, hd, heads, qrows, pos0, sliding, "fp32");
        const algorithmError = difference(actual, oracle);
        const precisionError = difference(actual, reference);
        // A deliberately modest tolerance for float32 reduction/quantizer ties.
        // Precision error is reported, not treated as an implementation failure.
        assert(algorithmError.maxAbs < 0.002, `GPU/CPU algorithm mismatch: ${algorithmError.maxAbs}`);
        return { dtype, mode, headDim: hd, sliding, capacity: clone.capacity, allocatedBytes: cacheBytes([cache]), copiedBytes: copied, algorithmError, precisionError };
    } finally {
        await device.queue.onSubmittedWorkDone().catch(() => {});
        ops.releaseAll(garbage);
        if (out) ops.release(out);
        qBuffer?.destroy();
        clone?.dispose();
        cache.dispose();
        ops.bindings.clear();
    }
}

// A validation error can leave the output buffer unwritten. Never interpret
// a numerical mismatch from that dispatch as a measured precision error.
async function scopedCase(device, label, execute) {
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    let result;
    let failure;
    try {
        result = await execute();
    } catch (error) {
        failure = error;
    }
    const validation = await device.popErrorScope().catch(error => error);
    const oom = await device.popErrorScope().catch(error => error);
    if (validation || oom) {
        const messages = [];
        if (validation) messages.push(`GPU validation: ${validation.message ?? validation}`);
        if (oom) messages.push(`GPU memory: ${oom.message ?? oom}`);
        if (failure) messages.push(`Numerical/dispatch result discarded: ${failure.message ?? failure}`);
        throw new Error(`${label}: ${messages.join(" / ")}`);
    }
    if (failure) throw new Error(`${label}: ${failure.message ?? failure}`, { cause: failure });
    return result;
}

export async function runKVSelfTest(onProgress = () => {}, onCaseComplete = () => {}, integerDot = "portable", nativeHalf = false) {
    if (!navigator.gpu) throw new Error("WebGPU unavailable");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No GPU adapter");
    const device = await adapter.requestDevice({requiredFeatures: nativeHalf ? ["shader-f16"] : []});
    let ops;
    let failedCase = "initialization";
    const results = [];
    try {
        await scopedCase(device, failedCase, () => { ops = new GPUOps(device, {integerDot, activationDtype: nativeHalf ? "native-fp16" : "fp32"}); });
        const modes = nativeHalf ? ["fp32", "native-fp16", "int8"].map(dtype => [dtype, "fp32"]) : MODES;
        for (const [dtype, mode] of modes) {
            for (const sliding of [true, false]) {
                failedCase = `${dtype} / ${mode} / ${sliding ? "sliding" : "full"}`;
                onProgress(`${results.length + 1}/${modes.length * 2}: ${failedCase}`);
                const result = await scopedCase(device, failedCase, () => runCase(device, ops, dtype, mode, sliding));
                result.nativeIntegerDot = ops.nativeIntegerDot;
                result.activationStorage = ops.nativeHalf ? "fp16" : "fp32";
                results.push(result);
                onCaseComplete(result);
            }
        }
        return results;
    } catch (error) {
        const failure = new Error(String(error.message ?? error), { cause: error });
        failure.failedCase = failedCase;
        failure.results = results;
        throw failure;
    } finally {
        try {
            ops?.dispose();
        } finally {
            device.destroy();
        }
    }
}
