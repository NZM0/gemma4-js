import {assertTurboBuild} from "../build-info.js";
import {
    GPUOps, GPUW4Linear, PREFILL_VARIANTS, uploadBytes, uploadF32, uploadF16, readF32, readF16,
    prepareEmbeddingGather, gatherEmbeddingRows, experimentalProjectionSources, onlineShader, checkedShaderPipeline
} from "../gpu-runtime.js";
import {TurboHeadReader} from "../head-reader.js";
import {float32ToHalfBits, halfBitsToFloat32} from "../half.js";
import {PRECISION_PRESETS} from "../precision-config.js";

const out = document.querySelector("#output");
const run = document.querySelector("#run");
const download = document.querySelector("#download");
const half = x => halfBitsToFloat32(float32ToHalfBits(x));
const f32 = Math.fround;
const U = GPUBufferUsage;
const width = 1536;
let report = null;

function log(text) {out.textContent += `${text}\n`;}
function assert(value, message) {if (!value) throw new Error(message);}
function compare(actual, expected, tolerance = 0) {
    assert(actual.length === expected.length, "Length mismatch");
    let maxAbs = 0;
    for (let i = 0; i < actual.length; i++) {
        assert(Number.isFinite(actual[i]) && Number.isFinite(expected[i]), `Non-finite value at ${i}`);
        maxAbs = Math.max(maxAbs, Math.abs(actual[i] - expected[i]));
    }
    assert(maxAbs <= tolerance, `Max absolute error ${maxAbs} exceeds ${tolerance}`);
    return {count: actual.length, maxAbs, tolerance};
}
function bf16(bits) {
    const word = new Uint32Array([bits << 16]);
    return new Float32Array(word.buffer)[0];
}
function cpuMac(acc, left, right, {operand, multiplication, accumulation}) {
    const lowOperand = operand === "fp16" || multiplication === "fp16";
    const a = lowOperand ? half(left) : left;
    const b = lowOperand ? half(right) : right;
    const p = multiplication === "fp16" ? half(a * b) : f32(a * b);
    return accumulation === "fp16" ? half(half(acc) + half(p)) : f32(acc + p);
}
function cpuAdd(a, b, math) {return math.accumulation === "fp16" ? half(half(a) + half(b)) : f32(a + b);}

// Two small shards: exercise both ends, duplicates, ordering, signed INT4/8,
// different scales per group and per row, plus BF16 direct decoding.
async function checkGather(device, bits, nativeHalf) {
    const chunks = [], resident = [], files = new Map();
    const metadata = [], expectedRows = [];
    const ids = [5, 0, 3, 2, 3, 1, 5, 4];
    try {
        for (let start = 0; start < 6; start += 3) {
            const rows = 3;
            const values = new Float32Array(rows * width);
            if (!bits) {
                const data = new Uint16Array(rows * width);
                for (let i = 0; i < data.length; i++) {
                    const code = [0, 0x3f81, 0xbf87, 0x3d01, 0xbd03, 0x4000][(i + start + Math.floor(i / width)) % 6];
                    data[i] = code;
                    values[i] = bf16(code);
                }
                const buffer = uploadBytes(device, new Uint8Array(data.buffer), U.STORAGE, "gather-test-bf16");
                resident.push(buffer);
                chunks.push({start, rows, buffer});
            } else {
                const packed = new Uint8Array(rows * width * bits / 8);
                const scales = new Uint16Array(rows * width / 32);
                for (let i = 0; i < scales.length; i++) scales[i] = [0x3b81, 0x3c03, 0x3c81, 0x3d07][(i + start) % 4];
                for (let i = 0; i < values.length; i++) {
                    const q = (i * 5 + start * 3 + Math.floor(i / width)) % (1 << bits) - (1 << (bits - 1));
                    const raw = q & ((1 << bits) - 1);
                    if (bits === 8) packed[i] = raw;
                    else packed[i >> 1] |= raw << ((i & 1) * 4);
                    values[i] = f32(q * bf16(scales[i >> 5]));
                }
                const scaleBytes = new Uint8Array(scales.buffer);
                const p = uploadBytes(device, packed, U.STORAGE, "gather-test-packed");
                resident.push(p);
                const s = uploadBytes(device, scaleBytes, U.STORAGE, "gather-test-scales");
                resident.push(s);
                chunks.push({start, rows, packed: p, scales: s});
                metadata.push({start, rows, packed: `p${start}`, scales: `s${start}`});
                files.set(`p${start}`, new Blob([packed]));
                files.set(`s${start}`, new Blob([scaleBytes]));
            }
            for (let i = 0; i < rows; i++) expectedRows.push(values.slice(i * width, (i + 1) * width));
        }
        const expected = new Float32Array(ids.length * width);
        for (let i = 0; i < ids.length; i++) expected.set(expectedRows[ids[i]], i * width);
        if (bits) {
            const cpuReader = Object.assign(Object.create(TurboHeadReader.prototype), {bits, width, chunks: metadata, files});
            compare(await cpuReader.embeddingRows(ids), expected);
        }
        const pipe = await prepareEmbeddingGather(device, bits, nativeHalf);
        const buffer = gatherEmbeddingRows(device, pipe, chunks, ids, bits, nativeHalf);
        try {
            const actual = await (nativeHalf ? readF16 : readF32)(device, buffer, expected.length);
            return compare(actual, nativeHalf ? Float32Array.from(expected, half) : expected);
        } finally {buffer.destroy();}
    } finally {resident.forEach(b => b.destroy());}
}

function makeLinear(device, seed) {
    const inDim = 64, outDim = 19, groups = 2;
    const packed = new Uint32Array(outDim * inDim / 8);
    const scales = new Uint16Array(outDim * groups);
    const weights = new Float32Array(outDim * inDim);
    for (let i = 0; i < scales.length; i++) scales[i] = [0x3b81, 0x3c05, 0x3c21][(i + seed) % 3];
    for (let o = 0; o < outDim; o++) {
        for (let j = 0; j < inDim; j++) {
            const q = (j * 3 + o * 5 + seed) % 16 - 8;
            const i = o * inDim + j;
            packed[i >> 3] |= (q + 8) << ((i & 7) * 4);
            weights[i] = f32(q * bf16(scales[o * groups + (j >> 5)]));
        }
    }
    const p = uploadBytes(device, new Uint8Array(packed.buffer), U.STORAGE, "body-packed");
    let s;
    try {
        s = uploadBytes(device, new Uint8Array(scales.buffer), U.STORAGE, "body-scales");
        return {linear: new GPUW4Linear(device, "synthetic", inDim, outDim, 32, p, s), weights};
    } catch (error) {p.destroy(); s?.destroy(); throw error;}
}
function projectionOracle(values, rows, weights, math, nativeHalf, tiled) {
    const input = 64, output = 19;
    const expected = new Float32Array(rows * output);
    for (let r = 0; r < rows; r++) for (let o = 0; o < output; o++) {
        let acc = 0;
        if (tiled) {
            for (let j = 0; j < input; j++) acc = cpuMac(acc, values[r * input + j], weights[o * input + j], math);
        } else {
            const partials = new Float32Array(8);
            for (let part = 0; part < 8; part++) for (let j = part * 8; j < part * 8 + 8; j++) {
                partials[part] = cpuMac(partials[part], values[r * input + j], weights[o * input + j], math);
            }
            for (let step = 4; step; step >>= 1) for (let lane = 0; lane < step; lane++) partials[lane] = cpuAdd(partials[lane], partials[lane + step], math);
            acc = partials[0];
        }
        expected[r * output + o] = nativeHalf ? half(acc) : acc;
    }
    return expected;
}
async function checkProjection(device, config) {
    const ops = new GPUOps(device, config);
    const resources = [];
    const results = [];
    try {
        const a = makeLinear(device, 1); resources.push(a.linear);
        const b = makeLinear(device, 2); resources.push(b.linear);
        await ops.preparePrecision(config.kvCacheDtype, config.attentionDtype);
        const {nativeHalf, projectionMath: math} = ops;
        const read = nativeHalf ? readF16 : readF32;
        const valueAt = i => f32((i % 17 - 8) * 0.071 + 0.00019 * (i % 9));
        for (const [rows, variant, tileRows] of [[3, null, 8], [17, null, 8], [17, null, 16], [17, "wideDot4", 16], [17, null, 32]]) {
            await ops.preparePrefillTile(tileRows);
            if (variant) await ops.preparePrefillVariant(variant);
            if (tileRows === 16) await ops.preparePrefillGate();
            const variantConfig = variant ? PREFILL_VARIANTS[variant] : null;
            await ops.prepareMixedTile(tileRows, variantConfig);
            ops.setPrefillTile(tileRows); ops.setPrefillVariant(variant); ops.setPrefillGate(tileRows === 16);
            const values = Float32Array.from({length: rows * 64}, (_, i) => nativeHalf ? half(valueAt(i)) : valueAt(i));
            const x = ops.uploadActivation(device, values, U.STORAGE, "test-input");
            const garbage = [], outputs = [];
            try {
                const encoder = device.createCommandEncoder();
                const y = ops.w4(encoder, a.linear, x, rows, garbage); outputs.push(y);
                let pair = null, fused = null;
                if (rows < 8) {
                    pair = ops.pairedW4(encoder, a.linear, b.linear, x, rows, garbage); outputs.push(...pair);
                    fused = ops.pairedW4(encoder, a.linear, b.linear, x, rows, garbage, true); outputs.push(fused);
                } else if (tileRows === 16) {
                    fused = ops.prefillGate(encoder, a.linear, b.linear, x, rows, garbage); outputs.push(fused);
                }
                device.queue.submit([encoder.finish()]);
                const expectedA = projectionOracle(values, rows, a.weights, math, nativeHalf, rows >= 8);
                const expectedB = projectionOracle(values, rows, b.weights, math, nativeHalf, rows >= 8);
                // The native half conversion and FP32 arithmetic can have device-dependent
                // rounding. This is a tolerance check for new research modes, not bitwise parity.
                const tolerance = nativeHalf ? 0.002 : 0.00002;
                const result = {rows, tileRows, variant, linear: compare(await read(device, y, rows * 19), expectedA, tolerance)};
                if (pair) result.pair = [compare(await read(device, pair[0], rows * 19), expectedA, tolerance), compare(await read(device, pair[1], rows * 19), expectedB, tolerance)];
                if (fused) {
                    const expected = Float32Array.from(expectedA, (v, i) => {
                        const z = 0.7978845608028654 * (v + 0.044715 * v * v * v);
                        const value = 0.5 * v * (1 + Math.tanh(z)) * expectedB[i];
                        return nativeHalf ? half(value) : value;
                    });
                    result.fused = compare(await read(device, fused, rows * 19), expected, nativeHalf ? 0.003 : 0.00005);
                }
                results.push(result);
            } finally {ops.releaseAll([...garbage, ...outputs]); x.destroy();}
        }
        return results;
    } finally {resources.forEach(x => x.dispose()); ops.dispose();}
}

async function checkAttention(device, nativeHalf, kv, math) {
    const ops = new GPUOps(device, {
        activationDtype: nativeHalf ? "native-fp16" : "fp32",
        attentionMultiplication: math.multiplication, attentionAccumulation: math.accumulation
    });
    const count = 70, hd = 8, owned = [], garbage = [];
    const qValues = Float32Array.from({length: hd}, (_, i) => (i - 3) * 0.11 + 0.001);
    const kValues = Float32Array.from({length: count * hd}, (_, i) => (i % 17 - 8) / 32);
    const vValues = Float32Array.from({length: count * hd}, (_, i) => (i % 19 - 9) / 32);
    if (nativeHalf) for (let i = 0; i < hd; i++) qValues[i] = half(qValues[i]);
    function cache(values) {
        if (kv === "int8") {
            const words = new Uint32Array(count * (hd / 4 + 1));
            const scales = new Float32Array(words.buffer);
            for (let r = 0; r < count; r++) {
                const base = r * (hd / 4 + 1);
                scales[base] = 1 / 32;
                for (let d = 0; d < hd; d++) words[base + 1 + (d >> 2)] |= (Math.round(values[r * hd + d] * 32) & 255) << ((d & 3) * 8);
            }
            return uploadBytes(device, new Uint8Array(words.buffer), U.STORAGE, "int8-kv-test");
        }
        return (kv === "native-fp16" ? uploadF16 : uploadF32)(device, values, U.STORAGE, "kv-test");
    }
    try {
        await ops.preparePrecision(kv, math.operand);
        const q = ops.uploadActivation(device, qValues, U.STORAGE, "q-test"); owned.push(q);
        const k = cache(kValues); owned.push(k);
        const v = cache(vValues); owned.push(v);
        const encoder = device.createCommandEncoder();
        const output = ops.attention(encoder, q, k, v, 1, 1, hd, count, count - 1, false, 512, garbage, kv, math.operand);
        garbage.push(output);
        device.queue.submit([encoder.finish()]);
        const actual = await ops.readActivation(device, output, hd);
        // Match online-softmax state and FP16 accumulator boundaries, not an
        // offline normalized AV sum (which has different rounding points).
        let maximum = -3.4e38, normalizer = 0;
        const accum = new Float32Array(hd);
        for (let base = 0; base < count; base += 64) {
            const n = Math.min(64, count - base);
            const scores = new Float32Array(n);
            for (let t = 0; t < n; t++) for (let d = 0; d < hd; d++) scores[t] = cpuMac(scores[t], qValues[d], kValues[(base + t) * hd + d], math);
            const m = Math.max(maximum, ...scores);
            const correction = f32(Math.exp(maximum - m));
            normalizer = f32(normalizer * correction);
            const weights = Float32Array.from(scores, s => f32(Math.exp(f32(s - m))));
            for (const w of weights) normalizer = f32(normalizer + w);
            for (let d = 0; d < hd; d++) {
                let a = f32(accum[d] * correction);
                if (math.accumulation === "fp16") a = half(a);
                for (let t = 0; t < n; t++) a = cpuMac(a, weights[t], vValues[(base + t) * hd + d], math);
                accum[d] = a;
            }
            maximum = m;
        }
        const expected = Float32Array.from(accum, x => nativeHalf ? half(f32(x / normalizer)) : f32(x / normalizer));
        return compare(actual, expected, nativeHalf || math.accumulation === "fp16" ? 0.002 : 0.00002);
    } finally {ops.releaseAll(garbage); owned.forEach(b => b.destroy()); ops.dispose();}
}

async function main() {
    run.disabled = true;
    download.disabled = true;
    out.textContent = "";
    report = {build: assertTurboBuild(), started: new Date().toISOString(), cases: [], status: "running"};
    let device;
    async function test(name, fn) {
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        let result, error;
        try {result = await fn(); await device.queue.onSubmittedWorkDone();} catch (e) {error = e;}
        const validation = await device.popErrorScope();
        const memory = await device.popErrorScope();
        error ??= validation ?? memory;
        report.cases.push(error ? {name, status: "fail", error: String(error.message ?? error)} : {name, status: "pass", result});
        log(`${error ? "FAIL" : "PASS"} ${name}${error ? `: ${error.message ?? error}` : ""}`);
    }
    try {
        const adapter = await navigator.gpu.requestAdapter();
        assert(adapter, "No WebGPU adapter");
        const f16 = adapter.features.has("shader-f16");
        report.adapter = {shaderF16: f16, description: adapter.info?.description, vendor: adapter.info?.vendor};
        device = await adapter.requestDevice({requiredFeatures: f16 ? ["shader-f16"] : []});
        device.addEventListener("uncapturederror", e => {
            report.cases.push({name: "uncaptured GPU error", status: "fail", error: String(e.error?.message ?? e)});
            log(`FAIL uncaptured GPU error: ${e.error?.message}`);
        });
        for (const nativeHalf of f16 ? [false, true] : [false]) for (const bits of [0, 4, 8]) {
            await test(`Gather ${bits ? `INT${bits}` : "BF16"} -> ${nativeHalf ? "FP16" : "FP32"}`, () => checkGather(device, bits, nativeHalf));
        }
        if (f16) {
            await test("Projection nativeMath8 (FP16 product / FP32 sum)", () => checkProjection(device, PRECISION_PRESETS.nativeMath8));
            await test("Projection aggressive (FP16 product / FP16 sum)", () => checkProjection(device, PRECISION_PRESETS.aggressive));
            await test("Projection FP32 storage + FP16 operands", () => checkProjection(device, {
                activationDtype: "fp32", projectionDtype: "fp16", projectionMultiplication: "fp32", projectionAccumulation: "fp32",
                kvCacheDtype: "fp32", attentionDtype: "fp32"
            }));
            for (const kv of ["fp32", "native-fp16", "int8"]) {
                await test(`Attention ${kv} / FP16 product / FP32 sum`, () => checkAttention(device, true, kv, {operand: "fp16", multiplication: "fp16", accumulation: "fp32"}));
                await test(`Attention ${kv} / FP16 product / FP16 sum`, () => checkAttention(device, true, kv, {operand: "fp16", multiplication: "fp16", accumulation: "fp16"}));
            }
            await test("Attention FP32 activation + FP16 accumulator", () => checkAttention(device, false, "fp32", {operand: "fp32", multiplication: "fp32", accumulation: "fp16"}));
            // Compile additional independent operand/multiply/accumulate choices
            // in both activation storage types; no model weights needed.
            await test("Independent arithmetic shader compilation matrix", async () => {
                let compiled = 0;
                for (const nativeHalf of [false, true]) for (const math of [
                    {operand: "fp32", multiplication: "fp16", accumulation: "fp32"},
                    {operand: "fp32", multiplication: "fp32", accumulation: "fp16"},
                    {operand: "fp16", multiplication: "fp32", accumulation: "fp16"}
                ]) {
                    for (const [name, code] of Object.entries(experimentalProjectionSources(nativeHalf, math, 16, PREFILL_VARIANTS.wideDot4))) {
                        await checkedShaderPipeline(device, code, `compile-${name}`); compiled++;
                    }
                    for (const kv of ["fp32", "native-fp16", "int8"]) {
                        await checkedShaderPipeline(device, onlineShader(kv, math.operand, nativeHalf, math), `compile-attention-${kv}`); compiled++;
                    }
                }
                return {compiled};
            });
        } else report.cases.push({name: "Native FP16 tests", status: "skipped", reason: "shader-f16 unavailable"});
        report.status = report.cases.some(x => x.status === "fail") ? "fail" : f16 ? "pass" : "partial";
    } catch (error) {report.status = "fail"; report.error = String(error); log(`FAIL ${error}`);}
    finally {
        device?.destroy();
        report.finished = new Date().toISOString();
        log(`\nResult: ${report.status.toUpperCase()}`);
        run.disabled = false;
        download.disabled = false;
    }
}
try {
    log(`Build: ${assertTurboBuild()}`);
    assert(navigator.gpu, "WebGPU unavailable");
    run.disabled = false;
    run.onclick = main;
    download.onclick = () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 4)], {type: "application/json"}));
        const a = document.createElement("a"); a.href = url; a.download = `gemma4-turbo-1.1-validation-${Date.now()}.json`; a.click(); URL.revokeObjectURL(url);
    };
} catch (error) {log(String(error));}
