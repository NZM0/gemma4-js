# Phase 3C

Additive update for the existing custom-webgpu-turbo backend. Phase 2 model files are unchanged. Reference is unchanged.

- W4 tiled prefill: 8 token × 16 output × 64 K tile; short inputs retain parallel matvec.
- Compact greedy result: 16-byte GPU argmax record; full logits remain available through the non-compact API and diagnostic mode.
- Scratch pool: exact-size reuse, 32 MiB idle cap; excludes persistent model weights and KV buffers.

## Validation

Run `node custom-webgpu-turbo/phase3c-test.mjs` for CPU-side tests. Optional synthetic GPU checks: open `/custom-webgpu-turbo/phase3c-test.html` on the same server. No model files needed for that page. Then open `/custom-webgpu-turbo/index.html`, choose INT8, select the existing Phase 2 turbo-distribution and PLE directories, keep diagnostics off, and run the same 16-token quantum computing prompt. Compare generated IDs and timings against Phase 3B (269.90 ms prefill, 50.24 ms/token decode, 19.90 tok/s).

CPU tests and JS syntax checks pass. Actual GPU execution and real-model numerical parity remain unverified in the authoring environment. Threshold and idle pool limit are provisional.
