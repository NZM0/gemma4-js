# Reference 1.0.0 — packaging audit

Source basis: unified RC2 archive plus RC2 UI patch. Root README is based on
2026-12-05 source archive, since the intervening reference patches did not
replace it. Review any local README edits before applying. This package is
ready for final release checks. F4 passed on Mac (54/54, RC2 user-reported
log); final Remote smoke-test confirmation remains separate.

## Dependency and duplication audit

- `main.js` imports precision configuration, tokenizer and `reference-runtime.js`.
- `reference-runtime.js` always imports the same `gpu-runtime.js` and
  `gemma4-webgpu.js`; only the configuration and requested device features differ.
- `gemma4-webgpu.js` imports the common GPU runtime; the latter imports `half.js`.
- The preview-only FP16 directory and its redirect HTML are excluded from this release.
- Shader specialization happens during GPUOps construction; cache-format-specific
  operations still need small host-side branches when appending and binding.
- No TF.js, ONNX Runtime or Transformers.js import in the base engine. Remote
  model/tokenizer assets are external data, not runtime-library dependencies.
- Turbo and TF.js are outside this audit's scope; their independent code (including
  duplicate tokenizer implementations in other families) is not consolidated here.

## Runtime versus development

Buffer tracking, F3 synchronization/timing, historical fixtures and F4/F5 test
orchestration are confined to the developer scripts. Normal inference does not
import them. Detailed layer probes are guarded and stats are dynamically imported
only when diagnostics are requested. Lightweight probe calls/guards remain, as
removing them would change tested code and compromise regression observability.
The normal path still has full-logit readback, finite-logit validation, Top10,
cache bounds and GPU error handling. These are intentionally retained. Demo
requestAnimationFrame, decoding text, timing and DOM updates are in `main.js`,
not in the core engine. No new GPU compact argmax or Turbo change is included.

## Changes in this package

Release labels, cache-busting UI URL, root and base README, test page wording,
and release instructions. Retains the useful regression tools. No changes to
model math, WGSL, KV algorithms, model weights or tokenizer. The obsolete root
MERGE.md is not in the payload; move it outside the repo during installation.

## Test directory organization

Standalone tests, fixtures, test CSS and the decode audit guide now live in `tests/`. Public UI links were removed. `diagnostic-stats.js` remains in the runtime directory because the optional diagnostic API dynamically imports it. No production JS or WGSL changed in this organization step. Test import paths and asset URLs were updated. The hashes below cover unchanged runtime modules only.

## Unchanged file SHA-256

- `gemma4-webgpu.js`: `84a981edfd179426c33319c5bcf8cad3421fba00b047daccc5985870f9c30aed`
- `gpu-runtime.js`: `e195adc887475f3c144447ecdd6ac204cbbf391fd58cb0ba12068cbac7e57bba`
- `half.js`: `b5a9651a57f2564835fbb0af18a3d6111cfec808e20ade6489dc5ea895b44a4e`
- `precision-config.js`: `e4af15008dd2f3f67cb2a36bc5097f8e6184e6666c66324a0818eb5c821a0233`
- `reference-runtime.js`: `eda188d5777238f711b17be694af089c566564b9e12aadb8e69998bff62c82a2`
- `standalone-tokenizer.js`: `eb565c5eb5fd3d11e32305f8d9835dac61b91df52b75fa5858d6597a08b0ee49`
- `diagnostic-stats.js`: `38f11195bc8df008489874b9ac8c8f6e51e3d2f45e95cb3acb5a20ae84d903ce`
