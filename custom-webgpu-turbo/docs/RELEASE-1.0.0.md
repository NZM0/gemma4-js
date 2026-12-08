# Turbo 1.0.0 — audit and validation

## Evidence from previous reliability build (2026-12-08)

Real iPhone: all-in nativeTile8, INT8 head, WideDot4, 5 agents x 4 rounds. All 20 calls completed, ring wrap, snapshot, rewind and cleanup passed. 6533 tracked buffers created/destroyed, zero remaining. Injected transient HTTP failure recovered; a real 573440-byte PLE buffer was created and freed after a terminal embedding exception. Peak observed state allocation 53.10 MiB; peak tracked GPU allocation 1486.68 MiB. Tracking is not total OS/driver memory. First four 550-token prefill calls averaged 40.31s versus 67.61s before the reliability patch; not a controlled network benchmark. Source report: gemma4-turbo-iphone-model-1796699997341.json.

Earlier Mac tests (before I/O change): native8 compact decode 17.49 tok/s; nativeTile8 16.31 tok/s, nativeTile 16.15 tok/s. NativeTile compact prefill 3.390s, nativeTile8 3.778s. Both INT8 KV modes allocated 6.83 MiB in the 550+24 test versus 26.98 MiB FP32. NativeTile8 had 25/25 argmax matches in the Mac comparison. Different trials; no universal fastest claim. Native8 is the speed/memory default candidate, nativeTile8 has the stronger iPhone stress evidence.

## Changes since reliability build

- Remove packed FP16 execution and low-precision QK/AV. Keep native FP16, INT8 KV, standard FP32 path, and dynamic INT8 projection as a selectable experimental route. The shared source template for native half projection is not a second runtime. Keep INT4/INT8 packed data formats.
- Keep existing WideDot4, fusion, vector/paired projection, online attention, multi-state, ring, scratch, bind/uniform cache and compact argmax mechanisms. Remove unused materialized QK/softmax/AV shader pipelines.
- Preserve previous retry, grouped reads, exception cleanup and diagnostic probes. Add build identity check before model load and development-server no-store responses.
- Bound the legacy Remote BF16 in-memory file caches (64 MiB per cache, 128 MiB combined retained capacity; not a bound on transient memory or disk cache). Deduplicate concurrent reads, limit shard fetch concurrency, tolerate unavailable CacheStorage. Live legacy Remote BF16 transport remains untested in this candidate.
- Detect nonfinite head values before softcapping on FP32/experimental projection routes, as native route already does.
- UI Auto selects native8 if shader-f16 is available, otherwise reference. Explicit nativeTile8 is still selectable. No silent packed fallback. Model API default remains FP32.

## Mobile QAT

Google's mobile config has INT2/INT4 weights, static symmetric INT8 input/output quantization with tensor scales, and no required KV-cache quantization scheme. Current dynamic row INT8 projection can provide reusable integer dot mechanics, but is not compatible with the complete Mobile QAT contract without new weight decoding and scale/output handling. No claim that integer attention is never beneficial; no evidence to require it for this checkpoint. Config: https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-ct/blob/main/config.json

## RC1 validation and limits

12 host test scripts passed (including 62 reliability cases and the new release test); JS syntax checks passed. 146 generated native shader hashes across four native configurations and tile variants equal the preceding reliability source (whitespace ignored; capture does not compile or run WGSL). Development HTTP handler checks passed for ordinary, conditional, valid Range and invalid Range requests. Host tests use mock GPU/HTTP; no new physical GPU run for RC1. Native shader hash equality does not prove JS integration or driver correctness. Previous unexplained Safari termination is not fully diagnosed. No exhaustive absence-of-bugs claim. Short final browser kernel/smoke checks recommended before publishing; no requirement to repeat the completed long stress run unless a regression appears.

## Final startup fixes

The subsequent user smoke log reported `turbo-phase4-hf`, legacy prefill, and the retired QK/softmax/aout pipelines. The 2026-12-07 project archive contains that exact old build label; RC1 has a different stale label. That run therefore does not validate RC1. The final package uses ordinary relative module URLs without version query strings, verifies the actual module graph before loading, catches import failures before entering the model UI, checks WebGPU availability first, and logs the release constant. No changes to model arithmetic were made in this final step. Final real GPU smoke remains required; prior reliability evidence remains valid for the earlier build only.

Final package host checks: the 12 previous scripts pass again, including 62 reliability cases and 146 unchanged native WGSL hashes. A thirteenth startup test exercises the actual bootstrap and main module with a mock DOM, including dependency failure, stale entry, unavailable WebGPU, Bundled UI, and tokenizer failure recovery. Real browser/GPU smoke still pending.
