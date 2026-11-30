# Phase 3D+ GPU profiling

Use the same local INT8 distribution and PLE directory as Phase 3D.
Open `custom-webgpu-turbo/index.html?profile=1` before loading the model.
A supported adapter requests the optional `timestamp-query` feature; otherwise ordinary generation continues and a message reports that profiling is unavailable.
Keep Detailed diagnostic OFF. Run the usual quantum computing prompt with at least 12 output tokens. The first two decode calls are warmup, then up to eight decode calls are instrumented. Prefill is not instrumented. The rest of generation runs normally.

Send `GPU PROFILE SUMMARY` and generated IDs. Each sample reports pass durations by semantic group and by pipeline label. `meanPassSumMs` is the sum of compute pass intervals; `meanGpuSpanMs` is the span from first pass start to last pass end, including gaps. Neither is an exclusive end-to-end wall time. Copies (including KV), CPU file I/O, CPU embedding decoding, uploads, readback and synchronization are not separately timestamped. PLE row dequantization is included when using the W4 PLE GPU path. Timestamp quantization can produce zero-duration passes. Instrumentation and extra resolve/readback affect timing; do not compare instrumented throughput directly to ordinary Phase 3D. No shader math is modified.

Without `?profile=1`, the optional feature is not requested and timestamps are not written. CPU/mock tests: `node custom-webgpu-turbo/phase3d-profile-test.mjs`. Actual timestamp support and GPU execution must be checked on the target browser. No browser tests performed in the development environment.
