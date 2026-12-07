export const presets = Object.freeze({
    original: Object.freeze({ activationDtype: "fp32", accumulation: "fp32", attentionAccumulation: "fp32", kvCacheDtype: "fp32" }),
    mixed: Object.freeze({ activationDtype: "fp16", accumulation: "fp32", attentionAccumulation: "fp32", kvCacheDtype: "fp16" }),
    memory: Object.freeze({ activationDtype: "fp16", accumulation: "fp32", attentionAccumulation: "fp32", kvCacheDtype: "int8" }),
    aggressive: Object.freeze({ activationDtype: "fp16", accumulation: "fp16", attentionAccumulation: "fp16", kvCacheDtype: "fp16" }),
});

export function validatePrecision(config) {
    const { activationDtype, accumulation, attentionAccumulation, kvCacheDtype } = config;
    if (!["fp32", "fp16"].includes(activationDtype) || !["fp32", "fp16"].includes(accumulation)
        || !["fp32", "fp16"].includes(attentionAccumulation) || !["fp32", "fp16", "int8"].includes(kvCacheDtype)) {
        throw new Error("Unknown precision configuration");
    }
    if (activationDtype === "fp32" && (accumulation !== "fp32" || attentionAccumulation !== "fp32" || kvCacheDtype !== "fp32")) {
        throw new Error("Original FP32 preset currently supports only FP32 accumulation and FP32 KV.");
    }
    return { activationDtype, accumulation, attentionAccumulation, kvCacheDtype };
}
