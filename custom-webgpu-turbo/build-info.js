// Verify imported modules, not just source files served over HTTP.
import * as module0 from "./gpu-runtime.js";
import * as module1 from "./gemma4-webgpu.js";
import * as module2 from "./bundled-loader.js";
import * as module3 from "./head-reader.js";
import * as module4 from "./parameter-io.js";
import * as module5 from "./native-precision.js";
import * as module6 from "./projection-precision.js";
import * as module7 from "./kv-precision.js";
import * as module8 from "./precision-config.js";
import * as module9 from "./prefill-profile.js";
import * as module10 from "./inference-state.js";
import * as module11 from "./half.js";
import * as module12 from "./standalone-tokenizer.js";

export const TURBO_RELEASE = "turbo-1.1.0";

export function assertTurboBuild() {
    const modules = {
        "gpu-runtime.js": module0,
        "gemma4-webgpu.js": module1,
        "bundled-loader.js": module2,
        "head-reader.js": module3,
        "parameter-io.js": module4,
        "native-precision.js": module5,
        "projection-precision.js": module6,
        "kv-precision.js": module7,
        "precision-config.js": module8,
        "prefill-profile.js": module9,
        "inference-state.js": module10,
        "half.js": module11,
        "standalone-tokenizer.js": module12,
    };
    const mismatches = Object.entries(modules).filter(([, module]) => module.TURBO_BUILD !== TURBO_RELEASE);
    if (mismatches.length) {
        throw new Error(`Mixed Turbo build: ${mismatches.map(([name, module]) => `${name}=${module.TURBO_BUILD ?? "old/unversioned"}`).join(", ")}; expected ${TURBO_RELEASE}. Reload all modules.`);
    }
    return TURBO_RELEASE;
}
