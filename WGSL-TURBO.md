# WGSL Turbo

Independent text-only Gemma 4 E2B-it inference in JavaScript and WebGPU/WGSL. No external ML runtime. The original reference remains available.

## Prepare model data

From the project root, with Python and NumPy installed, first build the original compact distribution if it does not already exist:

```sh
python tools/prepare_webgpu_distribution.py /path/to/gemma-4-E2B-it-qat-w4a16-ct
```

Then create both tied embedding/LM head precisions:

```sh
python tools/prepare_turbo_distribution.py webgpu-distribution/core.safetensors turbo-distribution
```

For INT8 only append `--bits 8`; for INT4 only append `--bits 4`. The output directory must not exist. Existing Phase 2 output can be copied unchanged instead. The converter preserves remaining CORE tensors byte-for-byte, uses group size 32, BF16 scales and signed symmetric quantization. PLE and tokenizer are reused from the original distribution.

```
webgpu-distribution/core.safetensors
webgpu-distribution/ple-w4/manifest.json
webgpu-distribution/ple-w4/*.bin
turbo-distribution/core-no-head.safetensors
turbo-distribution/manifest.json
turbo-distribution/head-int8/
turbo-distribution/head-int4/
tokenizer/gemma4/
```

## Run

Local files: `npm run serve`, then open `http://localhost:8000/custom-webgpu-turbo/`. Select local CORE/PLE and, for quantized heads, Turbo distribution. Remote mode uses the existing Hugging Face CORE and BF16 tied head; Remote Turbo mode supports INT8/INT4 from the new repository. GitHub Pages serves the UI, not the ignored model weights.

Bundled / same server: run `python3 serve_bundled.py` with the existing `~/local-https/cert.pem` and `key.pem` (or `--cert` and `--key`). Open `https://MAC_IP:8000/custom-webgpu-turbo/` on iPhone. Select Bundled and INT8, context 4096, diagnostics off. Use a trusted LAN only: this development server serves the project directory, not a hardened public endpoint. Do not put credentials in the served directory. Cordova offline file transport is not implemented.

## Validation and performance

Mac M4 INT8 local: 40.27 tokens/s, 24.83 ms/token, 167.5 ms prefill (16 tokens). iPhone 16e Safari INT8 bundled: 4.69 tokens/s, 213.12 ms/token, 3015 ms prefill, 160.95 s preload. Both generated the same 41 token IDs on the quantum computing prompt. Different loading/transport paths; not a controlled hardware benchmark. One initial iPhone load failed, a subsequent attempt succeeded; cause unconfirmed. Sustained use, cold-start reliability and offline app deployment remain unverified.

Phase 3E Mac report: 51 PASS, 4 MEASURED, zero failures. BF16 reference vs Turbo short-logits RMSE 2.535e-5, boundary positions 511/512/513 and 638/639/640 passed, reset exact, tracked GPU buffers balanced. INT8 short-logits RMSE 0.02952; INT4 0.41448. Both argmax matched; top-10 overlap 10/10 and 8/10 respectively. These are fixture results, not broad quality benchmarks or independent Google implementation parity. The reference includes the LM-head tanh input clamp from Phase 3A.

Raw reports: `validation/phase3e-mac.json`, `validation/phase4-iphone.txt` (LAN address redacted).

Run combined browser validation via `custom-webgpu-turbo/phase3e-test.html` with local original CORE, PLE and Turbo distribution. GPU tests require a supported browser. CPU checks: `python tools/test_turbo_distribution.py`, `python test_bundled.py`, `node test_range.mjs`, and `node custom-webgpu-turbo/phase3b-test.mjs` (also phase3c, phase3d, phase3d-profile, phase3d-vector).

Implementation details and profiling notes are retained in `custom-webgpu-turbo/PHASE*.md`. Model weights are excluded from Git. Review upstream model terms before distributing derived weights.

## Remote Turbo distribution

Select **Remote / Hugging Face (Turbo)**, then INT8 or INT4. Default URL: `https://huggingface.co/NZM0/gemma-4-E2B-it-webgpu-turbo/resolve/main/`. Publish the matching HF release kit first. The old Remote BF16, Local and Bundled modes remain available. The tokenizer is served from the existing GitHub Pages tokenizer directory. Remote HTTP range/CORS behavior and mobile stability require live testing. Upstream Gemma 4 QAT weights are Apache-2.0; preserve upstream notices and mark modifications.
