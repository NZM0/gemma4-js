# Phase 3D

Merge this archive into the experimental gemma4-js directory. Existing Reference and Phase 2 weights are unchanged.

- Decode (<8 rows): paired K/V projections and fused Gate/Up/GELU. Q remains separate to stay within the guaranteed eight storage bindings per stage without duplicating weights. Tiled prefill unchanged; layer-1 diagnostic probes retain separate projections.
- Immutable uniform cache: 2048 entries maximum; no in-flight overwrites. Overflow uses transient buffers released after submission. Bind group identity cache: 2048 entries, LRU, cleared at reset. Scratch pool unchanged.
- Host timing: forwardHostMs includes CPU embedding/PLE I/O and encoding/submission; headAndQueueWaitMs includes head, argmax and outstanding queued GPU work. Neither is isolated GPU kernel timing.
- Optional `index.html?fusion=off` disables paired kernels only, leaving caches enabled. No weight conversion needed.

CPU: `node custom-webgpu-turbo/phase3d-test.mjs`. GPU (user-side): `/custom-webgpu-turbo/phase3d-test.html` runs synthetic tests without weights. Main: `/custom-webgpu-turbo/index.html`, INT8, diagnostics OFF, same prompt as Phase 3C. Compare generated IDs, prefill, throughput and optimization counters. Phase 3C baseline: 179.60 ms, 28.61 tok/s.

No browser GPU execution performed by author. CPU mock tests do not establish WGSL numerical parity or speedup. Full QKV fusion, command submission batching, isolated GPU timestamp profiling and split-KV are not implemented. Cache limits and row threshold are provisional.
