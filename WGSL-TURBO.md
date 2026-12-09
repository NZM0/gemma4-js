# WGSL Turbo

Independent text-only Gemma 4 E2B-it inference in JavaScript and WebGPU/WGSL. No external ML runtime. The original reference remains available.

## Turbo 1.1.0

GPU tied embedding gather is enabled by default and can be disabled before model load. BF16, INT8 and INT4 head buffers are reused without changing the parameter format. Custom FP16 products and accumulation are available independently for projection and attention; `nativeMath8` and `aggressive` are explicit research presets. Auto and established preset arithmetic remain unchanged. See [release notes and validation coverage](custom-webgpu-turbo/docs/RELEASE-1.1.0.md).

## Turbo 1.0.0 (historical)

The 1.0.0 UI defaults to Auto precision (Native FP16 + INT8 KV if supported, otherwise FP32) and WideDot4. Native Tile + INT8 KV is also selectable. The original FP32 constructor defaults remain. Packed FP16 execution and low-precision QK/AV have been retired; dynamic INT8 projection remains experimental. See [runtime presets](custom-webgpu-turbo/README.md) and [release audit](custom-webgpu-turbo/docs/RELEASE-1.0.0.md). The measurements and default statements below describe historical phases, not new release GPU measurements.

## Prepare model data

From the project root, with Python and NumPy installed, first build the original compact distribution if it does not already exist:

```sh
python tools/prepare_webgpu_distribution.py /path/to/gemma-4-E2B-it-qat-w4a16-ct
```

Then create both tied embedding/LM head precisions:

```sh
python tools/prepare_turbo_distribution.py webgpu-distribution/core.safetensors turbo-distribution
```

For INT8 only append `--bits 8`; for INT4 only append `--bits 4`. The output directory must not exist. Existing Phase 2 output can be copied unchanged instead. The converter preserves remaining CORE tensors byte-for-byte, uses group size 32, BF16 scales and signed symmetric quantization. PLE and tokenizer are reused from the original distribution.

```
webgpu-distribution/core.safetensors
webgpu-distribution/ple-w4/manifest.json
webgpu-distribution/ple-w4/*.bin
turbo-distribution/core-no-head.safetensors
turbo-distribution/manifest.json
turbo-distribution/head-int8/
turbo-distribution/head-int4/
tokenizer/gemma4/
```

## Run

Local files: `npm run serve`, then open `http://localhost:8000/custom-webgpu-turbo/index.html`. Select local CORE/PLE and, for quantized heads, Turbo distribution. Remote mode uses the existing Hugging Face CORE and BF16 tied head; Remote Turbo mode supports INT8/INT4 from the new repository. GitHub Pages serves the UI, not the ignored model weights.

Bundled / same server: run `python3 serve_bundled.py` with the existing `~/local-https/cert.pem` and `key.pem` (or `--cert` and `--key`). Open `https://MAC_IP:8000/custom-webgpu-turbo/index.html` on iPhone. Select Bundled and INT8, context 4096, diagnostics off. Use a trusted LAN only: this development server serves the project directory, not a hardened public endpoint. Do not put credentials in the served directory. Cordova offline file transport is not implemented.

## Validation and performance

Mac M4 INT8 local: 40.27 tokens/s, 24.83 ms/token, 167.5 ms prefill (16 tokens). iPhone 16e Safari INT8 bundled: 4.69 tokens/s, 213.12 ms/token, 3015 ms prefill, 160.95 s preload. Both generated the same 41 token IDs on the quantum computing prompt. Different loading/transport paths; not a controlled hardware benchmark. One initial iPhone load failed, a subsequent attempt succeeded; cause unconfirmed. Sustained use, cold-start reliability and offline app deployment remain unverified.

Phase 3E Mac report: 51 PASS, 4 MEASURED, zero failures. BF16 reference vs Turbo short-logits RMSE 2.535e-5, boundary positions 511/512/513 and 638/639/640 passed, reset exact, tracked GPU buffers balanced. INT8 short-logits RMSE 0.02952; INT4 0.41448. Both argmax matched; top-10 overlap 10/10 and 8/10 respectively. These are fixture results, not broad quality benchmarks or independent Google implementation parity. The reference includes the LM-head tanh input clamp from Phase 3A.

Raw reports: `validation/phase3e-mac.json`, `validation/phase4-iphone.txt` (LAN address redacted).

Run combined browser validation via `custom-webgpu-turbo/tests/phase3e-test.html` with local original CORE, PLE and Turbo distribution. GPU tests require a supported browser. CPU checks: `python tools/test_turbo_distribution.py`, `python test_bundled.py`, `node test_range.mjs`, and `node custom-webgpu-turbo/tests/phase3b-test.mjs` (also phase3c, phase3d, phase3d-profile, phase3d-vector).

Implementation details and profiling notes are retained in `custom-webgpu-turbo/docs/PHASE*.md`. Model weights are excluded from Git. Review upstream model terms before distributing derived weights.

## Remote Turbo distribution

Select **Remote / Hugging Face (Turbo)**, then INT8 or INT4. Default URL: `https://huggingface.co/NZM0/gemma-4-E2B-it-webgpu-turbo/resolve/main/`. Publish the matching HF release kit first. The old Remote BF16, Local and Bundled modes remain available. The tokenizer is served from the existing GitHub Pages tokenizer directory. Remote HTTP range/CORS behavior and mobile stability require live testing. Upstream Gemma 4 QAT weights are Apache-2.0; preserve upstream notices and mark modifications.

## Prefill profiles (December 2026)

The Turbo runtime remains a single engine with the same model distribution, tokenizer, KV-cache layout and decode kernels. The default `Legacy Turbo` profile retains the original 8-row prefill, 128-token blocks, no additional layer fences and no pass grouping. The additional profiles remain opt-in for compatibility, including after the INT8 device-level integration tests.

| Profile | Prefill tile | MLP fusion | Block | Fence | Grouping |
| --- | --- | --- | --- | --- | --- |
| Legacy | 8-row standard | Off | 128 | 0 | Off |
| Wide | 16-row, K=32, N=32, scalar | On | 32 | 5 | Off |
| Dot4 | 16-row, K=64, N=16, vector dot | On | 32 | 5 | Off |
| WideDot4 | 16-row, K=32, N=32, vector dot | On | 32 | 5 | Off |

Wide is recommended for the tested Mac M4 configuration; WideDot4 is recommended for the tested iPhone 16e configuration. Dot4 modes change floating-point accumulation order; they are not guaranteed bit-identical to scalar results. Custom allows supported combinations of row sharing, prefill fusion, Wide, Dot4, block size, fence interval and pass grouping. Fusion/Wide/Dot4 require 16-row tiles. Packed/Deep experimental variants remain in source for reproducibility but are not exposed as production profiles. Decode optimizations are unchanged. Do not select a large block or remove fences on mobile without testing: prior mobile GPU crashes occurred with larger workloads. Pass grouping is optional rather than default because the measured gain was small.

Programmatic use (while the model is idle, after awaiting outstanding GPU work):

```js
import { applyPrefillProfile } from "./prefill-profile.js";

await applyPrefillProfile(model, "wideDot4");
// Or: await applyPrefillProfile(model, "wide", { fusion: false, block: 32, fence: 5 });
```

The configuration API does not implicitly reset KV state. Switch profiles at a session boundary and call `model.resetCache()` before starting a new prompt. `Auto` is opt-in: the first eligible prompt provides 32 valid token IDs, and the runtime warms three candidates, then measures three compute-only samples per candidate in alternating order. It drains the input GPU work before timing the compute region. The median selects a candidate; the tuning uses a temporary state when live KV exists and discards temporary outputs. This is a short-block heuristic, not a guarantee of the fastest long-context configuration. The browser UI persists only the selected mode, keyed by browser/adapter/precision when adapter identity is available; otherwise it remembers it for the current loaded model. Retune can be explicitly requested. If the device fails, reload and select a safer manual profile. The subsequent opt-in inference-state API is described below.

The GPU profiler keeps its historical `spanMs` and `totalMs` fields but also reports `inputPassMs` and `forwardBlocks` (position, pass sum, first-to-last timestamp span). Input PLE dequantization can occur before the embedding read completes; the historical span can therefore include input wait and inter-block gaps. Neither a sum of GPU pass timestamps nor `forwardMs - inputMs` is a direct measurement of exclusive GPU execution time.

### Integration gate

Use `custom-webgpu-turbo/tests/prefill-release-test.html` on Mac and iPhone. Model source can be Bundled (default, including HTTP Range transfer) or local file selection. Select INT8 and Wide for the Mac candidate; INT8 and WideDot4 for iPhone. Both profiles in the comparison use 32-token blocks and fence 5, including Legacy for a fair kernel comparison. One model load; the synthetic public fixture is 483 tokens extended to 640. Tests include legacy/optimized logits, compact argmax, 512/639 boundaries, shared KV, eight greedy continuation steps, deterministic reset/replay, one grouping toggle, separated GPU timestamp ranges, and tracked buffer disposal. Optional Auto exercises the tuning function on the GPU (extra short trials). Save the report, including on failure; checkpoints are also saved to browser storage where available.

A complete run should report `completed: true`, `passed: true`, no FAIL/ERROR and zero live tracked buffers after dispose. This is a targeted regression suite against Legacy; existing independent Reference comparison results are not rerun by this page. INT4/BF16 can be selected if their distributions are available. The primary INT8 Mac/iPhone gate does not establish new INT4/BF16 parity or long-session thermal stability. The benchmark measures each long condition once, in fixed order, with CPU timing enabled and GPU timestamps disabled during the long trial. Reset preserves grown global cache allocations. The optimized profile may therefore start with larger allocated global KV than Legacy. The short timestamp trial is separate. Compare wall time and non-input timing, but do not extrapolate Safari network timings to Cordova without measurement.

CPU/mocked regression tests: `node custom-webgpu-turbo/tests/prefill-profile-test.mjs` plus existing Phase 3B, 3C, 3D, 3D-vector and 3D-profile scripts. The three INT8 browser integration runs below passed; Cordova regression and other precision configurations remain separate verification tasks. Legacy remains the default.


### December 2026 integration results

The root README summarizes the 483-token timing results. Raw reports:

- [Mac M4, Chrome, Wide](validation/prefill-release-mac-wide.json): 79 PASS, 0 FAIL, Auto skipped; 3388 tracked buffers created and destroyed.
- [iPhone 16e, Safari, Wide and Auto](validation/prefill-release-iphone-wide.json): 80 PASS, 0 FAIL; 3900 tracked buffers created and destroyed.
- [iPhone 16e, Safari, WideDot4](validation/prefill-release-iphone-wide-dot4.json): 79 PASS, 0 FAIL, Auto skipped; 3388 tracked buffers created and destroyed.

All report `completed: true`, `passed: true`, no GPU validation errors, and zero
remaining tracked GPU buffers. In the WideDot4 long trial the 483-token logits
RMSE was 7.305e-5; the largest absolute error among the logged WideDot4 logits
comparisons was 2.060e-4. All eight greedy continuation tokens matched Legacy.
The iPhone Auto trial selected WideDot4 (median 557 ms vs Dot4 775 ms and Wide
1148 ms for 32 tokens, excluding input preparation). Mac Auto was not exercised.

The separate timestamp trial on iPhone WideDot4 reported full span 2600.650 ms,
forward-block span 547.272 ms and forward pass sum 560.244 ms. This supports the
interpretation that the previous large span difference included time outside
the forward-block interval; it does not establish exact GPU utilization. The
pass sum exceeding the span also warrants caution in interpreting timestamps.

A subsequent normal iPhone chat with INT8 WideDot4 completed model preload,
16-token prefill, decode and stop-token handling. Cordova with the new kernels
has not yet been benchmarked. Do not report the projected offline speed as a
measured result.

### Kernel constants versus runtime controls

`prefill-profile.js` exposes rows (8/16/32), fusion, tile (standard/wide), dot4,
block (16/32/64/128), fence (0/5/10/15) and grouping (0/4/32). Fusion, Wide and
Dot4 require 16 rows. These controls select supported compiled configurations;
not every combination has been validated on physical hardware.

In `gpu-runtime.js`, the standard tile is K=64, N=16; Wide is K=32, N=32.
Prefill tiled shaders use 128 invocations per workgroup. Variant shader source
is generated from named K/N/vector/dot configurations in `PREFILL_VARIANTS`;
workgroup size and related indexing, dispatch geometry and accumulator layout
are not public arbitrary runtime knobs. Deep and Packed variants remain in
experimental source but are not selectable via the public profile API.
Dot4 also enables vector unpacking. Altering arbitrary tile dimensions or lane
counts would require coordinated shader/dispatch changes and new parity and
performance tests. The current Auto search chooses among three supported
profiles, not arbitrary tile parameters.

## Inference state reuse (Phase C Final)

See [state API](custom-webgpu-turbo/docs/INFERENCE-STATE-PHASE-B.md) and [ordinary inference regression](custom-webgpu-turbo/docs/INFERENCE-STATE-C-FINAL.md). The three state validation reports are included under `validation/inference-state-*.json`. The three ordinary-inference regression reports also passed. The manual iPhone Legacy chat smoke test confirmed generation, user Stop, regeneration and stop-token termination. Existing chat behavior and default profile are unchanged. See the regression document for measured times and remaining limitations.
