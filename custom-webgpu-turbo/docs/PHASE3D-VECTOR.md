# Phase 3D++ — Packed weight vectorization

Base: turbo-phase3d-profile. No distribution conversion or Reference changes.

- INT8 head: fixed 8 packed u32 words per group, unpack4xI8 and FP32 vec4 dot.
- INT4 head: fixed 4 packed u32 words per group, signed nibble decode and two FP32 vec4 dots per word.
- W4 body: offset-binary nibble decode, two FP32 vec4 dots per word, scale applied to the word sum. Applies to short-row W4, paired KV and fused Gate/Up/GELU. Tiled prefill remains unchanged.
- Original workgroup sizes, reduction topology, storage formats, output softcap, and model parameters retained. Floating-point reassociation may change logits slightly.
- `?vector=off` selects original scalar kernels for A/B comparison. `?profile=1&vector=off` enables profiling of that baseline. `?fusion=off` still works independently.
- New shader labels in profiles: head8-vector, head4-vector, w4-vector, w4-pair-vector, w4-gate-vector. Existing profile groups remain unchanged.

## Tests

Run `node custom-webgpu-turbo/phase3d-vector-test.mjs` for source, mock routing/binding and exhaustive packing tests. Previous CPU/mock tests also pass. Open `custom-webgpu-turbo/phase3d-vector-test.html` for actual GPU comparison (both head precisions vs scalar GPU and CPU, body W4/fused kernels vs scalar GPU). No model weights required. GPU tests not executed in the development container.

Run normal INT8 generation and compare token IDs and latency with Phase 3D (30.62 tokens/s). For a profile, use `index.html?profile=1`. Do not compare profiled throughput directly to ordinary throughput. INT4 quality, numerical parity across actual model inputs, and iPhone performance are unverified.
