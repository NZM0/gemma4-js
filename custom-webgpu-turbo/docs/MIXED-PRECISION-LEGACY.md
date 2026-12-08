# WGSL Turbo Mixed Precision — experimental integration

Base: gemma4-js(20261205-073640).zip. Merge this patch into a copy of that project. Existing model files, tokenizer, QAT weights, and existing weight/head-bit selection are unchanged. No weight conversion is required. The default Reference preset selects the original FP32 arithmetic paths with the same quantized model weights; this is not an unquantized Google checkpoint.

## Modes and boundaries

- KV storage: FP32, packed FP16, packed INT8 with one FP32 scale per row (K and V separately).
- Attention: FP32, FP16 QK/AV/both, INT8 QK/AV/both. Low-precision attention requires matching KV storage. FP16 rounds the operands to half and uses FP32 products/accumulation; it does not require shader-f16 and is not a native half arithmetic benchmark. INT8 products use i32 accumulation; scale application and output are FP32.
- Projection: original FP32, packed FP16 activation, packed INT8 activation; independently choose FP32 arithmetic or matching low-precision operands. W4A8 uses existing signed-decoded W4 values and original BF16 group scales, with integer partial dot products and FP32 scale application. FP16 rounds dequantized weights/operands to half, then computes FP32 products and accumulation. Quantized W4/W8 heads also supported; BF16 head remains on original path. No new model-wide weight copy. Packed activations are temporary; original FP32 activations may coexist, so peak activation memory is not guaranteed to decrease.
- Softmax, RMSNorm, RoPE, GELU, residual stream, final softcap and output stay FP32.
- Existing paired, fused Gate/Up, tiled 8/16/32 row and wide/vector topology retained in the mixed projection paths. Original paths remain available. Native packed integer dot is selected only when WGSL language feature is reported; choose portable to compare. Native instruction throughput is not guaranteed.
- Precision settings are immutable per model load; reload to change. CPU offload, paged KV, COW, INT4 KV are not included.

## Run

Use the existing HTTPS Range server (`python3 serve_bundled.py`, default port 8000, existing certificate/key required). Open `https://localhost:8000/custom-webgpu-turbo/` or use the existing iPhone HTTPS address. The chat page has presets and Custom settings. Validation: `custom-webgpu-turbo/mixed-precision-test.html`.

First click **Run all kernel tests** (no model weights), save JSON. If it passes, select the existing model source and head bits, and run selected comparison. Reference is always first. Each model mode runs sequentially on its own device, with fixed teacher-forced tokens for full-vocabulary logit comparisons, then independent free generation. Quality prompts are smoke tests, not a full benchmark. Optional multi-state stress uses identical policy per agent, clones and releases working states, and reports cache budget exhaustion separately. GPUBuffer tracking is allocation bookkeeping, not physical process memory. Partial results are stored locally and can be exported after reload (last partial report). Save reports before starting a new test.

## Validation status at delivery

Node syntax and existing host/mock tests plus mixed-state and mixed-precision host tests passed. Actual WebGPU shader compilation, GPU numeric accuracy and performance of the new standalone paths, end-to-end quality and iPhone stress remain to be tested. Local Chromium GPU initialization was unavailable. Prior werewolf INT8 KV/FP32 attention evidence is not evidence for the new W4A8 or FP16 projection kernels. No recommended default change yet.

Host tests: run `node mixed-precision-host-test.mjs`, `node mixed-state-layout-test.mjs`, `node inference-state-test.mjs`, `node phase3b-test.mjs`, `node phase3c-test.mjs`, `node phase3d-test.mjs`, `node phase3d-profile-test.mjs`, `node phase3d-vector-test.mjs`, `node prefill-profile-test.mjs` from this directory.
