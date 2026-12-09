import assert from "node:assert/strict";
import { PRECISION_PRESETS, resolvePrecisionPreset, requiresShaderF16 } from "../precision-config.js";
import { arithmeticOptions, experimentalMacShader } from "../native-precision.js";

globalThis.GPUBufferUsage = {STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8};
const {GPUOps, experimentalProjectionSources, onlineShader, PREFILL_VARIANTS, embeddingGatherShader} = await import("../gpu-runtime.js");
const types = ["fp32", "fp16"];
const combinations = types.flatMap(operand => types.flatMap(multiplication => types.map(accumulation => ({operand, multiplication, accumulation}))));
let sources = 0;
const structuralCheck = source => {
    assert.equal((source.match(/\{/g) ?? []).length, (source.match(/\}/g) ?? []).length);
    assert.equal((source.match(/\(/g) ?? []).length, (source.match(/\)/g) ?? []).length);
    assert.equal((source.match(/\[/g) ?? []).length, (source.match(/\]/g) ?? []).length);
    assert.ok(source.includes("fn main"));
    sources++;
};
for (const half of [false, true]) {
    for (const math of combinations) {
        for (const [rows, variant] of [[8, null], [16, null], [32, null], ...Object.values(PREFILL_VARIANTS).map(v => [16, v])]) {
            const result = experimentalProjectionSources(half, math, rows, variant);
            for (const [kind, code] of Object.entries(result)) {
                structuralCheck(code);
                assert.equal((code.match(/enable f16;/g) ?? []).length, 1);
                assert.match(code, /experimentalMac\(/);
                assert.ok(!/\b(?:acc\d*|a[GWUgu]\d+)\s*\+=/.test(code), kind);
                assert.ok(code.includes(`array<${half ? "f16" : "f32"}>`));
                if (math.multiplication === "fp16") assert.ok(code.includes("f32(f16(left) * f16(right))"));
                if (math.accumulation === "fp16") assert.ok(code.includes("f32(f16(a) + f16(b))"));
                if (variant?.dot && kind.startsWith("tiled")) assert.match(code, /a[GWU]\d+ = experimentalDot4\(/);
            }
        }
        for (const kv of ["fp32", "native-fp16", "int8"]) {
            const code = onlineShader(kv, math.operand, half, math);
            structuralCheck(code);
            assert.match(code, /var<workgroup> scores:array<f32,64>/);
            assert.match(code, /var<workgroup> state:array<f32,3>/);
            if (Object.values(math).includes("fp16")) {
                assert.match(code, /score = experimentalMac/);
                assert.match(code, /a = experimentalMac/);
                if (kv === "int8") assert.match(code, /kval = f32\(kWord/);
            }
        }
    }
    for (const bits of [0, 4, 8]) structuralCheck(embeddingGatherShader(bits, half));
}
assert.throws(() => arithmeticOptions({multiplication: "int8"}));
assert.match(experimentalMacShader({operand: "fp16"}), /f32\(f16\(left\)\) \* f32\(f16\(right\)\)/);
assert.equal(resolvePrecisionPreset("auto", true).preset, "native8");
assert.equal(resolvePrecisionPreset("auto", false).preset, "reference");
assert.throws(() => resolvePrecisionPreset("aggressive", false), /shader-f16/);
assert.ok(requiresShaderF16({activationDtype: "fp32", kvCacheDtype: "fp32", attentionAccumulation: "fp16"}));
assert.ok(requiresShaderF16({activationDtype: "fp32", kvCacheDtype: "fp32", projectionDtype: "fp16"}));
// Exercise actual model-local pipeline selection and preparation using fake GPU.
const device = {
    features: new Set(["shader-f16"]),
    limits: {maxComputeWorkgroupStorageSize: 65536},
    queue: {writeBuffer() {}},
    createBuffer: ({size}) => ({size, destroy() {}}),
    createShaderModule({code, label}) {return {code, label, async getCompilationInfo() {return {messages: []};}};},
    createComputePipeline: options => options,
    createComputePipelineAsync: async options => options
};
for (const config of [PRECISION_PRESETS.nativeMath8, PRECISION_PRESETS.aggressive, {
    activationDtype: "fp32", kvCacheDtype: "fp32", projectionDtype: "fp16", attentionDtype: "fp16",
    projectionMultiplication: "fp16", projectionAccumulation: "fp32", attentionMultiplication: "fp16", attentionAccumulation: "fp32"
}]) {
    const ops = new GPUOps(device, config);
    await ops.preparePrecision(config.kvCacheDtype, config.attentionDtype);
    assert.equal(ops.experimentalProjection, true);
    assert.ok(ops.experimentalForCurrentTile().decode.label.startsWith("experimental-body"));
    assert.ok(ops.kvPipelines.get(`online-${config.kvCacheDtype}-${config.attentionDtype}`));
    await ops.preparePrefillTile(16);
    await ops.preparePrefillGate();
    for (const variant of ["wide", "dot4", "wideDot4"]) {
        await ops.preparePrefillVariant(variant);
        ops.setPrefillTile(16);
        ops.setPrefillVariant(variant);
        await ops.prepareMixedTile(16, ops.prefillVariant.config);
        assert.ok(ops.experimentalForCurrentTile().tiledGate);
    }
    assert.equal(ops.precisionSummary().projectionAccumulation, config.projectionAccumulation);
    if (config.activationDtype === "native-fp16") assert.ok(ops.mixedForCurrentTile().head8.label.startsWith("mixed-"));
    ops.dispose();
}
assert.throws(() => new GPUOps(device, {activationDtype: "int8", projectionDtype: "int8", projectionAccumulation: "fp16"}), /INT8 projection/);
assert.throws(() => new GPUOps({...device, features: new Set()}, {projectionAccumulation: "fp16"}), /shader-f16/);
console.log(`PASS ${sources} generated shader source structures; custom precision selection and pipeline preparation (host only; not WGSL compilation).`);
