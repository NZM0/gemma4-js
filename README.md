# gemma4-js

> Custom WebGPU Reference 1.0.1 / WGSL Turbo 1.1.0 — December 2026 (unified FP32 / Native FP16 / INT8 KV)

A from-scratch JavaScript port / runtime project for **Gemma 4 E2B-it**.

This repository contains five execution paths in two runtime families: Custom
WebGPU (base and Turbo) and TensorFlow.js (three research references). The base
WebGPU runtime shares one implementation across its supported precision settings.

## Live site

GitHub Pages:

```text
https://nzm0.github.io/gemma4-js/
```

Public compact model distribution:

```text
https://huggingface.co/NZM0/gemma-4-E2B-it-webgpu-w4
```

Base model:

```text
google/gemma-4-E2B-it-qat-w4a16-ct
```

## Implementations

```text
node-reference/
    TensorFlow.js Node reference
    dense BF16 original checkpoint
    intentionally slow and straightforward

browser-tfjs-webgl-original/
    TensorFlow.js WebGL
    original Google QAT W4A16 checkpoint
    research / debugging reference

browser-tfjs-webgl-distribution/
    TensorFlow.js WebGL
    core.safetensors + W4 PLE shards
    readable reference for the compact distribution format

custom-webgpu/
    Custom WebGPU / WGSL runtime
    core.safetensors + W4 PLE shards
    Local Files OR Remote Hugging Face + Browser Cache
```

The fifth path is `custom-webgpu-turbo/`: the independent optimized WGSL runtime, with BF16, INT8 and INT4 tied embedding/LM-head modes. See [WGSL Turbo](WGSL-TURBO.md).

The base WebGPU precision presets share a single model implementation, reader,
tokenizer and WGSL source generator in `custom-webgpu/`. Turbo and the three
TensorFlow.js paths remain independent. Turbo 1.1.0 supports native
FP16 and INT8 KV, with optimized presets and a separate experimental INT8 projection.

## Recommended runtime

For optimized local or same-server inference, use `custom-webgpu-turbo/`. For the existing public remote distribution, the original runtime remains available:

```text
custom-webgpu/
```

The published UI defaults to **Remote / Hugging Face** and loads model data
from:

```text
https://huggingface.co/NZM0/gemma-4-E2B-it-webgpu-w4/resolve/main
```

No local model checkpoint is required.

The same runtime retains **Local files** mode for offline use, research,
modified weights, and debugging. **Bundled / same server** is also available in Reference 1.0.1 using `serve_bundled.py` and the original CORE/PLE distribution.

## Custom WebGPU: unified precision runtime

The base runtime defaults to Native FP16 Mixed (FP16 storage with FP32
accumulation). Original FP32 is available on adapters without `shader-f16`.
Memory Efficient additionally uses symmetric INT8 KV storage. Aggressive and
custom FP16 accumulation settings are selectable research configurations with limited validation. The existing QAT INT4 body,
W4 PLE and BF16 tied head distribution is unchanged. Turbo's INT8/INT4 head
formats are not supported by this base runtime.

See [Custom WebGPU](custom-webgpu/README.md) for settings, API, measured results,
limitations and release checks. The base runtime is a WebGPU regression reference,
not an independently verified Google BF16 implementation. Developer tests are grouped in `custom-webgpu/tests/`, separate from normal
generation and not linked from the public UI. The preview-only FP16 directory is not part
of the release; use `custom-webgpu/` for all base precision presets.

## Tokenizer memory optimization

See [compact standalone BPE tokenizer](TOKENIZER_MEMORY.md) for the lossless memory optimization and host verification.

## WGSL Turbo 1.1.0

GPU tied embedding gather reuses resident BF16, INT8 or INT4 LM-head weights, avoiding embedding row reads during inference. PLE loading is unchanged. Custom precision exposes independent operand, product and accumulation settings for projection and attention. Existing Auto and established presets retain their arithmetic settings. See the [1.1.0 release notes](custom-webgpu-turbo/docs/RELEASE-1.1.0.md) for measured results and validation limits.

## WGSL Turbo: optimized prefill

The existing Turbo engine now supports opt-in prefill profiles without changing
model weights or tokenizer. Wide + Dot4 is the Turbo UI default;
Legacy remains selectable. In `custom-webgpu-turbo/`, select **Prefill profile** under Runtime.

| Profile | Suggested use |
| --- | --- |
| Legacy Turbo (original) | Original behavior and regression baseline |
| Wide (scalar accumulation) | Mac M4; exact logits in the tested INT8 fixture |
| Dot4 | Vector accumulation with the standard tile |
| Wide + Dot4 | iPhone 16e; fastest tested prefill profile |
| Auto | Opt-in short-block device benchmark |
| Custom | Individual supported prefill settings |

On mobile, prefer the tested 32-token blocks and five-layer fences. Legacy
uses 128-token blocks and no additional layer fences, which can be unstable
with long mobile prompts. Dot4 changes FP32 accumulation order and may produce
small numerical differences.

### Measured prefill performance

483-token synthetic fixture, INT8 tied head, 32-token blocks, fence 5 for both
Legacy and optimized profiles, grouping off. Each long condition was measured
once in fixed order. Bundled here means same-server HTTP range loading, not
Cordova offline files.

| Device / profile | Forward, Legacy → optimized | Excluding input preparation | Non-input speedup |
| --- | ---: | ---: | ---: |
| Mac M4 / Wide | 5.402 → 3.711 s | 4.091 → 2.450 s | 1.67× |
| iPhone 16e / Wide | 94.791 → 73.918 s | 41.490 → 18.748 s | 2.21× |
| iPhone 16e / WideDot4 | 92.542 → 62.171 s | 41.410 → 9.723 s | 4.26× |

All three integration reports completed and passed. Wide matched Legacy logits
exactly in these fixtures; WideDot4 passed tolerance checks and reproduced all
eight greedy continuation IDs. These are targeted regression results, not a
claim of universal bitwise equivalence or independent Google reference parity.
Non-input time is not exclusive GPU time. Cordova performance, long-session
stability and new INT4/BF16 integration parity have not been established.

See [WGSL Turbo](WGSL-TURBO.md#prefill-profiles-december-2026) for configuration,
raw reports, benchmark methodology and validation instructions.

## Inference state reuse (December 2026)

The Turbo engine now exposes opt-in independent inference states, GPU-resident
snapshots, safe rewind and exact-token prefix reuse. The chat UI still uses
the ordinary single-state reset/greedy path. No model or WGSL kernel changes.
See [API and state semantics](custom-webgpu-turbo/docs/INFERENCE-STATE-PHASE-B.md)
and [Phase C Final regression gate](custom-webgpu-turbo/docs/INFERENCE-STATE-C-FINAL.md).
The three INT8 state validation reports passed (357 PASS in total). Three ordinary-inference regression reports also passed (33 PASS in total), with exact same-profile sampled logits and compact token IDs. With 320 of 483 tokens reused, including clone/switch, measured latency speedups were 2.724x (Mac Wide), 2.811x (iPhone Wide), and 2.944x (iPhone WideDot4). A complete prompt hit on iPhone Wide measured 344.11x (68.822 s to 0.200 s, one token recomputed); this includes HTTP input reads, excludes initial cache construction, and is not generation throughput. Normal chat remains opt-in-free: Generate resets the default state and does not use prefix reuse. See the regression report for limitations and raw data.

## Compact WebGPU distribution

The original multimodal checkpoint contains roughly 7.7 GiB of tensor payload.
For text-only browser inference this project builds:

```text
CORE                     ~1.73 GiB
quantized PLE W4         ~1.23 GiB
---------------------------------
text-only distribution   ~2.96 GiB
```

The CORE contains the original language-model QAT W4A16 weights required by the
runtime.

The very large BF16 per-layer embedding tensor:

```text
model.language_model.embed_tokens_per_layer.weight
[262144, 8960]
```

is additionally quantized to:

```text
signed symmetric W4
integer range: [-7, 7]
group size: 32
BF16 scale
zero point: none
64 shards
```

The public model files are hosted on Hugging Face rather than GitHub.

## Prepare tokenizer files

For local development from the original checkpoint:

```bash
python tools/prepare_tokenizer.py \
    ./gemma-4-E2B-it-qat-w4a16-ct
```

Prepared tokenizer files are served from:

```text
tokenizer/gemma4/
```

## Build the compact distribution

From the original QAT checkpoint:

```bash
python tools/prepare_webgpu_distribution.py \
    ./gemma-4-E2B-it-qat-w4a16-ct
```

This runs the distribution analysis, CORE extraction/verification, full PLE W4
builder, and tokenizer preparation.

Generated large model files belong in:

```text
webgpu-distribution/
```

and are intentionally ignored by Git.

## Local browser development

Install dependencies for the Node reference:

```bash
npm install
```

Start a static server:

```bash
npm run serve
```

Then open:

```text
http://localhost:8000/
```

The two browser TensorFlow.js pages use a pinned TensorFlow.js 4.22.0 CDN build
so the same static files work on GitHub Pages.

## Custom WebGPU model sources

### Remote / Hugging Face

This is the public default.

```text
https://huggingface.co/NZM0/gemma-4-E2B-it-webgpu-w4/resolve/main
```

The runtime expects:

```text
core.safetensors
ple-w4/manifest.json
ple-w4/ple-xxxxx-of-00064.bin
```

CORE is fetched using HTTP Range requests in 32 MiB chunks. PLE shards are
fetched only as needed. The browser Cache API is used when available.

### Local files

Choose:

```text
webgpu-distribution/core.safetensors
webgpu-distribution/ple-w4/
```

The PLE manifest is detected automatically inside the selected directory.

## Node reference

Example:

```bash
npm run generate:node -- \
    ./gemma-4-E2B-it/model.safetensors \
    "Explain quantum computing in one sentence." \
    ./gemma-4-E2B-it \
    2 \
    chat
```

The Node implementation intentionally uses `@tensorflow/tfjs`, not
`@tensorflow/tfjs-node`, and recomputes the prefix. It is kept as a readable
reference rather than a performance implementation.

## GitHub Pages

This repository is static-site compatible.

Recommended Pages setting:

```text
Settings
→ Pages
→ Deploy from a branch
→ main
→ / (root)
```

`.nojekyll` is included.

## Model license and attribution

The model distribution is derived from:

```text
google/gemma-4-E2B-it-qat-w4a16-ct
```

by Google DeepMind and is distributed separately on Hugging Face. Consult the upstream model terms and the model card before redistributing weights; source-code licensing does not replace model terms. The model card documents the transformations applied to the checkpoint.

See:

```text
https://huggingface.co/NZM0/gemma-4-E2B-it-webgpu-w4
```

for the model distribution and its license information.

## Status

Deployment smoke checks (repeat only for affected paths):

- Custom WebGPU Remote mode against the public Hugging Face repository.
- A second run uses browser cache as expected.
- GitHub Pages paths work from `https://nzm0.github.io/gemma4-js/`.
- Browser TensorFlow.js WebGL original path still works.
- Browser TensorFlow.js WebGL compact-distribution path still works.
- Custom WebGPU Local mode still works.

## Remote Turbo distribution

Select **Remote / Hugging Face (Turbo)**, then INT8 or INT4. Default URL: `https://huggingface.co/NZM0/gemma-4-E2B-it-webgpu-turbo/resolve/main/`. Publish the matching HF release kit first. The old Remote BF16, Local and Bundled modes remain available. The tokenizer is served from the existing GitHub Pages tokenizer directory. Remote HTTP range/CORS behavior and mobile stability require live testing. Upstream Gemma 4 QAT weights are Apache-2.0; preserve upstream notices and mark modifications.
