# Phase 4 — Bundled loading

Merge into the validated gemma4-js experiment directory. Put the existing
`turbo-distribution` beside `webgpu-distribution` (not inside it). Do not
reconvert weights. The original PLE directory is reused.

Run `python3 serve_bundled.py` from the merged project, with the existing
`~/local-https/cert.pem` and `key.pem`. Stop the old server on port 8000 first.
Use only a trusted LAN. The server exposes files in the project directory.
Open `https://MAC_IP:8000/custom-webgpu-turbo/index.html` on iPhone.
Choose Bundled / same server, INT8, max sequence 4096, diagnostic off.
Use INT4 only if needed. Do not enable profiling for first measurements.

The original GPU runtime and model implementation are unmodified. The loader
reuses their local File-like reader API, uses exact HTTP ranges, rejects HTTP
200 or invalid Content-Range, and never caches whole CORE or PLE shards.
Individual CORE tensors are still assembled in CPU memory. The range transport
is limited to four in-flight requests, each at most 4 MiB. Embedding and PLE
row requests can add network latency on every generated token. Cordova file
transport is not included. The existing Remote/HF mode is unchanged.

Tested: HTTP server partial responses, ordinary GET, 416; JS mocked range
assembly and rejection; JS syntax. Not tested: actual iPhone/Safari, TLS with
user certificates, end-to-end model loading, GPU execution.
