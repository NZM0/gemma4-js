import { validatePrecision } from "./precision-config.js";

// One model implementation and one set of precision-specialized WGSL templates.
export async function selectRuntime(config) {
    const precision = validatePrecision(config);
    const [runtime, model] = await Promise.all([import("./gpu-runtime.js"), import("./gemma4-webgpu.js")]);
    return {
        precision,
        runtime,
        Gemma4WebGPU: model.Gemma4WebGPU,
        requiredFeatures: precision.activationDtype === "fp16" ? ["shader-f16"] : [],
    };
}
