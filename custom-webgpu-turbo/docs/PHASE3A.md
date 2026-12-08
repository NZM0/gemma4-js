# Phase 3A — parallel kernels

Copy custom-webgpu-turbo alongside custom-webgpu in the existing repository. Open custom-webgpu-turbo/index.html using the existing local server and original CORE/PLE files. The optional custom-webgpu/gpu-runtime.js replacement only clamps the BF16 head tanh input.

Changes: parallel W4 projection (8 lanes per output), RMSNorm, QK norm/RoPE, PLE normalization. Original QAT nibble encoding (unsigned nibble minus 8), BF16 scales, epsilon, RoPE and PLE semantics retained. Reduction order differs.

Not yet implemented: INT8/INT4 tied head, tiled attention, tiled prefill, ring/dynamic KV, scratch reuse, GPU argmax. Do not use converted CORE with this intermediate version. No real GPU execution or official parity verification performed here. This is an intermediate source delivery, not an iPhone-ready engine.
