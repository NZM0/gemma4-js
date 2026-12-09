# Custom WebGPU Reference — 1.0.1 (unified source)

One source implementation for FP32 and Native FP16 with selectable KV storage.
`gemma4-webgpu.js` contains the shared model/forward; `gpu-runtime.js` contains
shared readers, buffer operations and WGSL templates. WGSL is specialized and
pipelines are constructed at initialization, not inside the GPU arithmetic loops.
The original direct constructor API defaults to FP32 and does not require
`shader-f16`; the demo defaults to the Mixed preset. This is an internal WebGPU
reference, not a claim of parity with Google JAX/BF16 or Hugging Face.

The unified runtime uses the native shader templates for both storage types. FP32 specialization
also inherits RC1's guarded optional RMSNorm scale, fully masked softmax handling,
and non-finite LM-head output preservation. The ordinary finite-input model math is intended to be unchanged. RC2 retained
the FP16 shader strings for all 12 native configurations. The Mac regression
compared historical top-10 logits and generated token sequences; it was not a
full historical logit parity test.

## Configuration

| Preset | Activation | Projection accumulation | QK/AV accumulation | KV storage |
| --- | --- | --- | --- | --- |
| Original | FP32 | FP32 | FP32 | FP32 |
| Mixed (default) | native f16 | FP32 | FP32 | native f16 |
| Memory Efficient | native f16 | FP32 | FP32 | INT8 |
| Aggressive | native f16 | FP16 | FP16 | native f16 |

Custom permits independent projection/attention accumulation and FP32, FP16,
or INT8 KV storage **with FP16 activation**. FP32 activation supports
only the all-FP32 configuration in this version. FP32 KV
storage with FP16 activation stores the already-rounded FP16 values exactly;
it does not recover lost precision. Original, Mixed and Memory Efficient were exercised in the Mac model regression. Other combinations have limited model-level validation; FP16 accumulation may reduce accuracy.
RMSNorm reductions, RoPE angle, softmax, attention scores/probabilities and
final logits retain FP32. Existing INT4 QAT weights, signed W4 PLE and BF16
head are unchanged. INT8/INT4 heads remain in Turbo, not this base runtime.

`precision-config.js` validates settings; `reference-runtime.js` selects the
matching precision and feature requirements before loading; both modes use the same reader and model classes. Native FP16 requires `shader-f16`.
INT8 KV stores symmetric signed bytes packed four per u32 with one FP32 scale
per row for K and V separately. Zero rows use scale 1. Invalid inputs are marked
with a non-finite scale bit pattern (propagation is subject to GPU floating-point
semantics; not an independent end-to-end non-finite detector). Cache writes
quantize on GPU; QK/AV decode individual values inline, without allocating an
expanded cache. The base cache is contiguous and uses the existing attention
window mask, not Turbo's ring, cloning or multi-state infrastructure.

At capacity 640, with 12 caches of width 256 and 3 of width 512, expected
allocated KV storage: FP32 22.5 MiB, FP16 11.25 MiB, INT8 5.69824 MiB
(includes both sets of per-row FP32 scales). The Mac model report recorded these allocated GPUBuffer capacities. They are not OS process memory measurements.

## Running

From repository root, use the existing `python3 serve_bundled.py` command and
open `https://localhost:8000/`. Choose Custom WebGPU. All base precision presets
use `custom-webgpu/`. Choose the configuration before preloading the model. For local
model files use the original `webgpu-distribution/core.safetensors` (including
BF16 tied head) plus the full `ple-w4/` folder. Bundled / same server uses those same files under `webgpu-distribution/` via bounded HTTP Range requests; run `serve_bundled.py`. Remote URL remains the existing
webgpu-w4 distribution. Do not select Turbo core-no-head here.

Programmatic use (in a browser with WebGPU):

```js
import { selectRuntime } from "./custom-webgpu/reference-runtime.js";
import { presets } from "./custom-webgpu/precision-config.js";

const selected = await selectRuntime(presets.memory);
const adapter = await navigator.gpu.requestAdapter();
const device = await adapter.requestDevice({ requiredFeatures: selected.requiredFeatures });
const reader = await selected.runtime.CorePlusRemoteW4PleReader.fromBaseUrl(baseUrl);
const model = new selected.Gemma4WebGPU(device, reader, {
    ...selected.precision,
    maxSeq: 640,
});
await model.load();
// Use model.greedy(ids, 0), resetCache(), dispose() as before.
```

## Release hygiene

Demo and validation pages are separate. Normal generation does not run GPU
buffer tracking, model comparison, detailed per-layer readback, or the
standalone shader compilation audit. Pipeline construction validation remains
at load time. Optional diagnostic hooks are retained for regression tests;
statistics code is dynamically imported only when diagnostic mode is requested.
The existing finite-logit scan, full-logit/top-10 API, cache bounds checks and
error handling remain intact. UI animation is in the demo, not the runtime.
No GPU compact-argmax modification in the base runtime. The Reference 1.0.1 update changes only UI labels and the independent Bundled loader; Reference arithmetic and TF.js are unchanged.

## Mac model regression (RC2, 2026-12-07)

Same local checkpoint; 550 prefill tokens, 24 forced decode tokens, six quality
prompts (256-token cap). The release packaging preserves the tested GPU runtime
and model source bytes.

| Mode | Prefill (s) | Quality decode (tokens/s) | KV allocation (MiB) | Argmax vs FP32 |
| --- | ---: | ---: | ---: | ---: |
| Original FP32 | 8.2474 | 16.57 | 22.50 | baseline |
| Native FP16 Mixed | 8.0153 | 16.99 | 11.25 | 25/25 |
| Memory Efficient | 8.7926 | 15.20 | 5.70 | 25/25 |

Both native modes matched the baseline generated IDs on all six test prompts;
798 diagnostic tensors per native mode reported no NaN/Inf. This is limited
regression evidence, not a general quality guarantee. The strict JSON fixture
failed in all modes because of Markdown fences; the reasoning fixture reached
its token cap. F3's short forced-decode audit did not reproduce the earlier
large FP16 slowdown. No further performance gain is claimed by this packaging.

## Development and release checks

All standalone developer tests and fixtures are in `tests/`. The public UI does not link to them. `diagnostic-stats.js` remains an optional runtime module, dynamically loaded only when diagnostics are requested.

Open `custom-webgpu/tests/native-fp16-test.html`. Kernel tests require no weights;
run them once per relevant implementation/device change. The model comparison
and decode audit are developer-only regression tools, not part of generation.
F5 compares Original, Mixed and Memory Efficient, with a 550-token prefill and
24 forced decode steps, crossing the 512-token attention window. Aggressive
and arbitrary custom combinations do not have the same real-model coverage.
Historical regression uses only saved top-10 values and generated IDs, not
full historical logits or model hashes.

F4 passed on Mac (54/54 checks, RC2 user-reported test log). Before publishing,
confirm a short Remote / Hugging Face generation on the final package
(including tokenizer and range requests). Test the
published Pages path after push. Full model iPhone endurance is deferred to
Turbo because the base BF16 tied head is large. No official Google parity or
mobile stability claim is made.

Host-only tests (Node 22):

```sh
node --experimental-default-type=module custom-webgpu/tests/host-test.mjs
```

Host validation covers half conversion, cache sizes, bounds, shader source
substitutions, mocked dispatches, FP32 feature independence, shared class
identity and precision-specific PLE pipelines. It does not compile WGSL or
execute arithmetic on a GPU.

For the application, import `gemma4-webgpu.js` directly and use the reader and
tokenizer modules as needed. `reference-runtime.js` is a load-time convenience
API, not a backend selector between independent engine packages. Do not bundle
`main.js`, HTML/CSS, the test page, test scripts or historical fixtures into an
application that uses the programmatic engine API. Optional diagnostic hooks
remain in the engine for regression use; with `diagnostic: false` (default),
no diagnostic readback or statistics module is used. If diagnostic mode will
be exposed in an application, include `diagnostic-stats.js` as well.
