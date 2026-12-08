import { GPUOps, uploadF32, uploadU32, readF32, supportsPackedIntegerDot } from "../gpu-runtime.js";
import { roundHalf, quantizeRow } from "./half-round.js";
import { kvRowBytes } from "../kv-precision.js";

function assert(condition, message) { if (!condition) throw new Error(message); }
function difference(actual, expected) {
    assert(actual.length === expected.length, "Output length mismatch");
    let squared = 0, maxAbs = 0, maxReference = 0;
    for (let i = 0; i < actual.length; i++) {
        assert(Number.isFinite(actual[i]) && Number.isFinite(expected[i]), "Nonfinite output");
        const error = Math.abs(actual[i] - expected[i]);
        maxAbs = Math.max(maxAbs, error);
        maxReference = Math.max(maxReference, Math.abs(expected[i]));
        squared += error * error;
    }
    return {maxAbs, rmse: Math.sqrt(squared / actual.length), maxReference};
}
function seeded(length, salt, magnitude = 0.7) {
    let seed = salt >>> 0;
    return Float32Array.from({length}, () => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return (seed / 4294967296 * 2 - 1) * magnitude;
    });
}
function weightWords(length, seed) {
    return Uint32Array.from({length}, (_, i) => Math.imul(i + seed, 2654435761) >>> 0);
}
function makeScales(rows, groups) {
    const data = new Uint32Array(Math.ceil(rows * groups / 2));
    const words = new Uint16Array(data.buffer);
    const choices = [0x3d1a, 0x3c80, 0x3da3, 0x3e01, 0x3c23];
    for (let i = 0; i < rows * groups; i++) words[i] = choices[i % choices.length];
    return data;
}
function scaleAt(scales, i) {
    const bits = new Uint32Array([((scales[i >> 1] >>> (16 * (i & 1))) & 65535) << 16]);
    return new Float32Array(bits.buffer)[0];
}
function activationRows(x, rows, width, dtype) {
    return Array.from({length:rows}, (_, r) => quantizeRow(x.subarray(r * width, (r + 1) * width), dtype === "native-fp16" ? "fp16" : dtype));
}
function oracle(x, weights, scales, m, n, k, dtype, projection, bits = 4, body = true) {
    const input = activationRows(x, m, k, dtype);
    const perWord = 32 / bits, mask = (1 << bits) - 1;
    const out = new Float32Array(m * n);
    for (let r = 0; r < m; r++) {
        for (let o = 0; o < n; o++) {
            let sum = 0;
            for (let j = 0; j < k; j++) {
                const idx = o * k + j;
                const raw = (weights[Math.floor(idx / perWord)] >>> (idx % perWord * bits)) & mask;
                const q = body ? raw - 8 : raw >= (1 << (bits - 1)) ? raw - (1 << bits) : raw;
                let w = q * scaleAt(scales, o * (k / 32) + Math.floor(j / 32));
                if (projection === "fp16") w = roundHalf(w);
                sum += input[r][j] * w;
            }
            out[r * n + o] = body ? sum : 30 * Math.tanh(Math.max(-10, Math.min(10, sum / 30)));
        }
    }
    return out;
}
function gate(a, b) {
    return a.map((v, i) => 0.5 * v * (1 + Math.tanh(Math.max(-10, Math.min(10, 0.7978845608028654 * (v + 0.044715 * v * v * v))))) * b[i]);
}
async function scoped(device, fn) {
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    let result, failure;
    try { result = await fn(); await device.queue.onSubmittedWorkDone(); }
    catch (error) { failure = error; }
    const errors = [await device.popErrorScope(), await device.popErrorScope()].filter(Boolean);
    if (errors.length) throw new Error(errors.map(x => x.message).join(" / "));
    if (failure) throw failure;
    return result;
}
async function configure(ops, profile) {
    const {rows, variant, fusion} = profile;
    await ops.preparePrefillTile(rows);
    if (variant) await ops.preparePrefillVariant(variant);
    if (fusion) await ops.preparePrefillGate();
    await ops.prepareMixedTile(rows, variant ? ops.prefillVariants.get(variant).config : null);
    ops.setPrefillTile(rows);
    ops.setPrefillVariant(variant);
    ops.setPrefillGate(fusion);
}
async function bodyCase(device, ops, rows, profile, kind) {
    const k = 96, n = 35; // partial K, partial output tile, odd number of scales
    const values = seeded(rows * k, 12345, 0.35);
    if (rows > 1) values.fill(0, 0, k);
    const wordsA = weightWords(n * k / 8, 1), wordsB = weightWords(n * k / 8, 13);
    const scales = makeScales(n, k / 32);
    const U = GPUBufferUsage;
    const owned = [], output = [], garbage = [];
    const upload = (data, u32 = false) => {
        const buf = u32 ? uploadU32(device, data, U.STORAGE) : ops.uploadActivation(device, data, U.STORAGE);
        owned.push(buf);
        return buf;
    };
    const x = upload(values);
    const make = (words) => ({name:"fixture", inDim:k, outDim:n, groupSize:32, groups:k/32, packed:upload(words, true), scales:upload(scales, true)});
    const a = make(wordsA), b = make(wordsB);
    try {
        await configure(ops, profile);
        const encoder = device.createCommandEncoder();
        output.push(ops.w4(encoder, a, x, rows, garbage));
        if (kind === "pair") {
            output.push(...ops.pairedW4(encoder, a, b, x, rows, garbage));
            output.push(ops.pairedW4(encoder, a, b, x, rows, garbage, true));
        } else if (kind === "fused") {
            output.push(ops.prefillGate(encoder, a, b, x, rows, garbage));
        }
        device.queue.submit([encoder.finish()]);
        const {activationDtype:dtype, projectionDtype:projection} = ops;
        const cpuA0 = oracle(values, wordsA, scales, rows, n, k, dtype, projection);
        const cpuB0 = oracle(values, wordsB, scales, rows, n, k, dtype, projection);
        const cpuA = ops.nativeHalf ? cpuA0.map(roundHalf) : cpuA0;
        const cpuB = ops.nativeHalf ? cpuB0.map(roundHalf) : cpuB0;
        const cpuGate = ops.nativeHalf ? gate(cpuA,cpuB).map(roundHalf) : gate(cpuA,cpuB);
        const refA = oracle(values, wordsA, scales, rows, n, k, "fp32", "fp32");
        const refB = oracle(values, wordsB, scales, rows, n, k, "fp32", "fp32");
        const expected = [cpuA], reference = [refA];
        if (kind === "pair") { expected.push(cpuA, cpuB, cpuGate); reference.push(refA,refB,gate(refA,refB)); }
        if (kind === "fused") { expected.push(cpuGate); reference.push(gate(refA,refB)); }
        const errors = [];
        for (let i = 0; i < output.length; i++) {
            const actual = await ops.readActivation(device, output[i], rows * n);
            const algorithmError = difference(actual, expected[i]);
            const precisionError = difference(actual, reference[i]);
            assert(algorithmError.maxAbs <= (ops.nativeHalf ? 0.003 : 0.001) * (1 + algorithmError.maxReference), `Body ${kind} algorithm mismatch: ${algorithmError.maxAbs}`);
            errors.push({algorithmError, precisionError});
        }
        return {rows, profile, kind, errors, packedBytes: rows * kvRowBytes(k, dtype)};
    } finally {
        await device.queue.onSubmittedWorkDone().catch(() => {});
        ops.releaseAll(garbage); ops.releaseAll(output);
        for (const b of owned) b.destroy();
        ops.bindings.clear();
    }
}
async function headCase(device, ops, bits) {
    const rows = 19, k = 1536, start = 3;
    const values = seeded(k, 24680, 0.15), words = weightWords(rows * k * bits / 32, 9), scales = makeScales(rows, 48);
    const x = ops.uploadActivation(device, values), chunk = {rows, start, packed:uploadU32(device, words, GPUBufferUsage.STORAGE), scales:uploadU32(device, scales, GPUBufferUsage.STORAGE)};
    const out = ops.emptyF32(rows + start), garbage = [];
    try {
        const enc = device.createCommandEncoder();
        ops.quantHeadChunk(enc, x, chunk, out, bits, garbage);
        device.queue.submit([enc.finish()]);
        const actual = (await readF32(device, out, rows + start)).slice(start);
        const expected = oracle(values, words, scales, 1, rows, k, ops.activationDtype, ops.projectionDtype, bits, false);
        const reference = oracle(values, words, scales, 1, rows, k, "fp32", "fp32", bits, false);
        const algorithmError = difference(actual, expected), precisionError = difference(actual, reference);
        assert(algorithmError.maxAbs <= 0.001 * (1 + algorithmError.maxReference), `Head ${bits} algorithm mismatch: ${algorithmError.maxAbs}`);
        return {bits, algorithmError, precisionError};
    } finally {
        await device.queue.onSubmittedWorkDone().catch(() => {});
        ops.releaseAll(garbage); ops.release(out); x.destroy(); chunk.packed.destroy(); chunk.scales.destroy(); ops.bindings.clear();
    }
}
export async function runProjectionSelfTest(onCase = () => {}, onProgress = () => {}, nativeHalf = false) {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter");
    const device = await adapter.requestDevice({requiredFeatures: nativeHalf ? ["shader-f16"] : []});
    const results = [];
    try {
        const modes = nativeHalf
            ? [["native-fp16", "fp32", "portable", "native"], ["native-fp16", "fp16", "portable", "native"]]
            : [["int8","fp32","portable"],["int8","int8","portable"]];
        if (!nativeHalf && supportsPackedIntegerDot()) modes.push(["int8","int8","auto"]);
        for (const [activationDtype, projectionDtype, integerDot, projectionStorage] of modes) {
            const ops = new GPUOps(device, {activationDtype, projectionDtype, integerDot, projectionStorage});
            const precision = ops.precisionSummary();
            try {
                onProgress(`Prepare ${activationDtype}/${projectionDtype}/${integerDot}`);
                await scoped(device, () => ops.preparePrecision());
                const cases = [
                    [3,{rows:8,variant:null,fusion:false},"pair"],
                    [9,{rows:8,variant:null,fusion:false},"single"],
                    [19,{rows:16,variant:null,fusion:true},"fused"],
                    [19,{rows:16,variant:"wideDot4",fusion:true},"fused"],
                    [33,{rows:32,variant:null,fusion:false},"single"]
                ];
                for (const [rows, profile, kind] of cases) {
                    onProgress(`${activationDtype}/${projectionDtype}/${integerDot}: ${rows} rows ${profile.variant ?? "standard"} ${kind}`);
                    const data = await scoped(device, () => bodyCase(device, ops, rows, profile, kind));
                    const record = {precision, ...data}; results.push(record); onCase(record);
                }
                for (const bits of [4,8]) {
                    onProgress(`${activationDtype}/${projectionDtype}/${integerDot}: head ${bits}`);
                    const record = {precision,...await scoped(device, () => headCase(device, ops, bits))}; results.push(record); onCase(record);
                }
                assert(ops.scratch.summary().live === 0, "Live scratch buffers after test");
            } finally { ops.dispose(); }
        }
        return results;
    } finally { device.destroy(); }
}
