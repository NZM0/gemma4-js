# Custom WebGPU / WGSL Turbo 1.1.0

One independent text-only WGSL engine. Model distribution, tokenizer, INT4 body and PLE, and BF16/INT4/INT8 tied head formats remain unchanged. See [distribution setup](../WGSL-TURBO.md).

See [release changes and validation](docs/RELEASE-1.1.0.md).

## Precision presets

| Preset | Activation | Projection | KV storage |
|---|---|---|---|
| Auto (UI default) | Native FP16 if supported, otherwise FP32 | Standard | INT8 if native, otherwise FP32 |
| `reference` | FP32 | Standard | FP32 |
| `native` | Native FP16 | Standard | Native FP16 |
| `native8` | Native FP16 | Standard | INT8 |
| `nativeTile` | Native FP16 | Native tile | Native FP16 |
| `nativeTile8` | Native FP16 | Native tile | INT8 |
| `kv8` | FP32 | Standard | INT8 |
| `nativeMath8` | Native FP16 | FP16 product / FP32 sum | INT8 |
| `aggressive` | Native FP16 | FP16 product / FP16 sum | Native FP16 |
| `projection8` (experimental) | FP32 stream, dynamic INT8 projection inputs | INT8 / INT32 dot | FP32 |

Established native presets use FP32 accumulation; all presets retain FP32 RMSNorm, Softmax, RoPE angle calculation and logits. Standard projection reads native activation storage directly; native tile uses its specialized projection shader. The existing presets compute QK and AV in FP32. New Custom research paths allow FP16 products and/or accumulation. INT8 KV stores row scales and reads compressed rows within attention. The UI defaults to WideDot4 (32-token blocks, five-layer fences). Precision is fixed at model creation. Native modes require `shader-f16` on the device; no packed FP16 fallback. Experimental INT8 projection uses dynamic row quantization and is **not** Mobile QAT support. Packed INT4 weights, INT8 KV/head and integer dot utilities remain.

```js
import { Gemma4WebGPU } from "./gemma4-webgpu.js";
import { PRECISION_PRESETS } from "./precision-config.js";
import { applyPrefillProfile } from "./prefill-profile.js";

// device was requested with shader-f16; reader and headReader are loaded separately.
const model = new Gemma4WebGPU(device, reader, {
    ...PRECISION_PRESETS.native8,
    headReader
});
await model.load();
await applyPrefillProfile(model, "wideDot4");
// Inference and state API as before. Dispose when finished.
```

Constructor defaults remain FP32 for API compatibility. UI Auto selects `native8` on shader-f16 devices; explicit `nativeTile8` is the configuration with previous iPhone multi-state stress evidence. Neither is a universal speed winner. See [release audit](docs/RELEASE-1.0.0.md).

## Validation

Browser tests: `tests/turbo-1.1-validation.html` (synthetic, no weights) and `tests/mixed-precision-test.html`; check the build ID before loading weights. Kernel tests need no weights. Historical regression tests and documents are retained; historical descriptions may refer to retired options. Host checks: `node custom-webgpu-turbo/tests/release-host-test.mjs` and `node custom-webgpu-turbo/tests/reliability-host-test.mjs` and `node custom-webgpu-turbo/tests/startup-host-test.mjs` from the repository root. See the 1.1.0 release notes for completed Mac tests and remaining iPhone/full-model validation limits.

## Release startup

Open `index.html` (or `tests/mixed-precision-test.html`) normally. All internal module imports use plain relative paths, including external API examples. A classic bootstrap catches import errors and verifies the imported build before enabling model loading. The development HTTPS server sends `Cache-Control: no-store`. Previously cached HTML or a fully cached old module graph is not automatically invalidated: check the expected build banner, and clear stale site data or use a fresh private tab if needed. GitHub Pages controls its own caching policy.
