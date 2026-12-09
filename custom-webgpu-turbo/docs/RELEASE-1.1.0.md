# Turbo 1.1.0 — December 9, 2026

Source update based on Turbo 1.0.0 (`c4eeeb0`). Includes all three tested development patches. Reference UI/loader update is versioned 1.0.1.

## Changes

- GPU tied embedding gather reuses resident BF16, INT8 or INT4 head weights and scales. No additional persistent weight allocation. PLE loading is unchanged. `embeddingGather: false` restores the CPU/file path. The UI switch is applied at model preload.
- Custom projection and attention precision exposes operand, product and accumulation settings. New `nativeMath8` and `aggressive` presets require shader-f16. Existing presets and Auto retain arithmetic settings. Existing FP32 WGSL paths are preserved. FP16 research paths may change rounding, overflow or performance; no claim of Reference bitwise parity or universal speedup. Softmax, normalization, RoPE angles and final logits retain FP32 processing.
- Custom settings have a dedicated panel. The developer validation page remains available at `tests/turbo-1.1-validation.html`, not linked from the normal UI.
- Reference 1.0.1 adds an independent Bundled / same server loader for original CORE and PLE. Both runtimes use Native FP16 labels; numerical caveats remain. No Reference arithmetic changes.
- No model parameter, manifest, tokenizer data or game changes. Existing HF distributions remain usable.

## Mac validation of 1.1.0-dev.1 (same inference code as 1.1.0)

Synthetic GPU report: [raw JSON](../../validation/turbo-1.1-mac-kernels.json). Apple adapter, shader-f16 supported, 17/17 cases passed, 48 arithmetic shader variants compiled. All six BF16/INT8/INT4 gather cases (FP32 and FP16 output) had maximum absolute error zero against the synthetic CPU oracle. Projection and attention cases passed their stated tolerances.

Real model smoke test: Bundled INT8 head, W4 PLE, WideDot4, 16-token prompt, FP16 activation/KV/projection/attention operands/products/sums, max 64 new tokens. Prompt: `Explain quantum computing in one sentence.`

| Metric | Gather OFF | Gather ON |
| --- | ---: | ---: |
| Preload (s) | 3.14 | 3.25 |
| Prefill (ms) | 197.10 | 175.60 |
| Decode (ms/token) | 32.86 | 29.27 |
| Decode (tokens/s) | 30.43 | 34.17 |
| Forward host (ms/token) | 11.0214 | 7.1333 |
| Head and queue wait (ms/token) | 21.8286 | 22.1238 |

The supplied generated ID arrays match exactly, as do the next token and stop token. Single ON/OFF pair, not a repeated benchmark: decode throughput +12.29%, prefill time -10.91%. No direct full-logit comparison, no isolated GPU timings, no direct read-count trace in these logs. Reference Bundled and revised UI were reported working by the user. No comparative performance claim for FP16 arithmetic versus FP32 arithmetic is made.

## Release coverage and limitations

Host tests validate generated shader sources, settings, loaders, startup and resource handling using mocks. They do not execute physical GPU code. The Mac GPU evidence above predates the final version-label/doc-only changes. Full-model gather parity across all head formats and long contexts, iPhone 1.1.0 performance and durability, and live GitHub Pages/remote transport remain unverified. Existing iPhone results in the 1.0.0 audit are historical, not 1.1.0 results. Keep Auto unchanged until device-specific comparisons justify a different recommendation.

For regression checks, use the host tests and the synthetic GPU page; for full-model validation use the existing mixed-precision test and compare gather on/off on the same checkpoint. No need to repeat unrelated historical tests merely because the release identifier changed.
