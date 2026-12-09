// Model-local presets; do not change precision on a loaded model.
// Weight / head distribution and prefill profile are independent settings.
export const PRECISION_PRESETS = Object.freeze({
    reference: Object.freeze({kvCacheDtype: "fp32", attentionDtype: "fp32", activationDtype: "fp32", projectionDtype: "fp32"}),
    native: Object.freeze({kvCacheDtype: "native-fp16", attentionDtype: "fp32", activationDtype: "native-fp16", projectionDtype: "fp32"}),
    native8: Object.freeze({kvCacheDtype: "int8", attentionDtype: "fp32", activationDtype: "native-fp16", projectionDtype: "fp32"}),
    nativeTile: Object.freeze({kvCacheDtype: "native-fp16", attentionDtype: "fp32", activationDtype: "native-fp16", projectionDtype: "fp16", projectionStorage: "native"}),
    nativeTile8: Object.freeze({kvCacheDtype: "int8", attentionDtype: "fp32", activationDtype: "native-fp16", projectionDtype: "fp16", projectionStorage: "native"}),
    kv8: Object.freeze({kvCacheDtype: "int8", attentionDtype: "fp32", activationDtype: "fp32", projectionDtype: "fp32"}),
    projection8: Object.freeze({kvCacheDtype: "fp32", attentionDtype: "fp32", activationDtype: "int8", projectionDtype: "int8"}),
    nativeMath8: Object.freeze({kvCacheDtype: "int8", attentionDtype: "fp16", activationDtype: "native-fp16", projectionDtype: "fp16", projectionMultiplication: "fp16", projectionAccumulation: "fp32", attentionMultiplication: "fp16", attentionAccumulation: "fp32"}),
    aggressive: Object.freeze({kvCacheDtype: "native-fp16", attentionDtype: "fp16", activationDtype: "native-fp16", projectionDtype: "fp16", projectionMultiplication: "fp16", projectionAccumulation: "fp16", attentionMultiplication: "fp16", attentionAccumulation: "fp16"})
});

export const PRECISION_LABELS = Object.freeze({
    reference: "FP32 Turbo (reference)",
    native: "Native FP16 (mixed / FP16 KV)",
    native8: "Native FP16 + INT8 KV (fast decode / low memory candidate)",
    nativeTile: "Native FP16 + Native Tile (fast prefill candidate)",
    nativeTile8: "Native Tile + INT8 KV (iPhone stress-tested)",
    kv8: "FP32 + INT8 KV (no shader-f16 required)",
    projection8: "INT8 Projection (experimental; not Mobile QAT)",
    nativeMath8: "Native FP16 products + FP32 sums / INT8 KV",
    aggressive: "Native FP16 products and sums / FP16 KV"
});

export function requiresShaderF16(precision) {
    return precision.activationDtype === "native-fp16" || precision.kvCacheDtype === "native-fp16" ||
        [precision.projectionDtype, precision.projectionMultiplication, precision.projectionAccumulation,
            precision.attentionDtype, precision.attentionMultiplication, precision.attentionAccumulation].includes("fp16");
}

export function resolvePrecisionPreset(preset, shaderF16, custom = null) {
    if (preset === "auto") preset = shaderF16 ? "native8" : "reference";
    const precision = preset === "custom" ? custom : PRECISION_PRESETS[preset];
    if (!precision || (preset !== "custom" && !Object.hasOwn(PRECISION_PRESETS, preset))) {
        throw new Error(`Unknown precision preset: ${preset}`);
    }
    if (requiresShaderF16(precision) && !shaderF16) {
        throw new Error("This preset requires shader-f16. Select Auto or an FP32 preset.");
    }
    return {preset, precision: {...precision}};
}

export const TURBO_BUILD = "turbo-1.1.0";
