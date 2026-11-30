# Phase 3E — combined validation

Add these files to the Phase 3D++ vector checkout. No engine files are replaced.
Open `/custom-webgpu-turbo/phase3e-test.html` on the same local server used for inference.
Select original core.safetensors, original ple-w4 directory, and Phase 2 turbo-distribution (both INT8 and INT4). Run combined validation once, then save JSON even if a test fails. Run on Mac first. The page loads four models sequentially on separate devices, never concurrently. It uses deterministic token IDs, so a tokenizer is unnecessary.

- E01: full vocabulary and final normalized hidden vector, same BF16 weights, short fixture.
- E02/E03: INT8/INT4 against Turbo BF16, same fixed short fixture; MEASURED rather than arbitrary quantization pass thresholds.
- E04: full CPU logits versus compact GPU argmax on the same hidden buffer.
- E05: Turbo 640-token automatic block partition versus irregular partition.
- E06/E07: Reference versus Turbo BF16 at 511/512/513 and 638/639/640. Reference uses chunks of at most 128.
- E08: cache lengths and capacities at each boundary, including global 512->1024 growth.
- E09: shared cache object identities, source layers 13/14, no independent cache in shared layers.
- E10: repeat short input after reset following long prefill.
- E11: explicit GPUBuffer create/destroy accounting; not physical GPU memory or driver leak proof. Device destroyed after every model.

Provisional parity thresholds: RMSE <= 0.01, max absolute difference <= 0.15, with identical argmax or a reference margin <= 2*max difference. Report includes relative L2, cosine and top-10 overlap. Thresholds are screening values, not official guarantees; review numerical results. Quantization is measured, not automatically approved. Fixed synthetic long input is not a quality benchmark. E08/E09 inspect structure and E06/E07 compare end-to-end numerical outputs; no individual K/V tensor comparison. INT8/INT4 boundary tests and independent official Google oracle comparison are outside this suite. This page has no performance claims. It stops on execution exceptions and permits saving partial reports.

GPU testing is intentionally left to the user's Mac. Static syntax and metric smoke tests only were run for this package.
