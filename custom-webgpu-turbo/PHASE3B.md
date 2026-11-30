# Phase 3B — memory and attention

Merge the enclosing directory into the experimental gemma4-js directory. Reference is unchanged.
Open custom-webgpu-turbo/index.html. Build: turbo-phase3b.

Local: select INT8 (default) or INT4, choose the complete Phase 2 turbo-distribution folder and the original ple-w4 folder. Original BF16 mode: choose BF16, original core.safetensors and ple-w4. Remote uses original BF16 only. No conversion or tokenizer changes.

New: signed group-32 quantized tied head and embedding, 4 MiB head uploads, tiled online attention with 64 keys per tile, local ring of up to 639 entries (512 + 128 - 1), global caches grow from 512 to maxSeq, 128-token prefill blocks, optional detailed diagnostic. Shared local/global KV remains as before. QK scores retain the original unscaled dot product. Quantized input embedding is dequantized from only the required file rows on CPU. Output head directly consumes packed GPU buffers.

Node validation: `node custom-webgpu-turbo/phase3b-test.mjs`. Covers CPU embedding decode, mock KV copy and ring/expansion indexing, and CPU online-softmax recurrence. These do not test WGSL execution or model numerical parity. WGSL compile and model testing remain required on a real browser. Keep Phase 3A as rollback.

Not included: tiled matrix multiplication, GPU argmax, reusable scratch pool, quantized remote/bundled loader, full official numerical audit. Existing CPU logits readback and per-layer work-buffer allocation remain. No actual memory/speed claim is made from estimates.
