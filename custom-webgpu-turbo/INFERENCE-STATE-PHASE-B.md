# Inference state / Prefix Cache — Phase B implementation (cache-state-b1)

Base: `f6c1260dce97907e8cf282e3dc2d72884d3f92c2` (Prefill release).
The new state API is opt-in. Existing `resetCache()`, `forward()`, `greedy()` and profile selection continue to use the default state. No WGSL changes, weight changes, automatic conversation caching, or game changes are included.

## API

After loading one `Gemma4WebGPU` model and applying the desired prefill profile, await operations serially. Do not modify internal buffers or state metadata directly.

```javascript
const A = model.defaultState;
const B = await model.createState();

// Keep an NPC's reusable prefix, using IDs from the complete rendered prompt.
const prefix = inputIds.slice(0, verifiedPrefixLength);
const prepared = await model.preparePrefix(prefix, {state: B});

// Copy only the retained KV ranges on the GPU into a working state.
const {state: working, copiedBytes, elapsedMs} = await model.cloneState(B);
await model.activateState(working);
const result = await model.prefillWithCache(inputIds, {compact: true});

// Decode by calling greedy([nextTokenId], absolutePosition, {compact: true}).
// The persistent B prefix remains unchanged while working is extended.
await model.activateState(A);
await model.releaseState(working);
await model.releaseState(B);
```

`createState()` returns a model-local opaque handle; `activateState()` switches references without copying the K/V buffers. The default state is always retained. To release another state, switch away from it first. `resetCache()` resets the active state only and retains its allocated capacities. `dispose()` releases all state and snapshot buffers along with the model.

```javascript
const {snapshot, copiedBytes, elapsedMs} = await model.saveCache();
// Do further inference or switch states.
await model.restoreCache(snapshot, {state: model.defaultState});
// Restore leaves the snapshot independent and reusable.
await model.releaseCache(snapshot);
```

- `stateInfo(handle)` returns copied token IDs, validity, position, allocated and retained bytes, and per-layer length/capacity/oldest metadata.
- `stateSummary()` counts unique physical state/snapshot allocations (not Shared KV aliases). `setCacheBudget(bytes)` limits tracked KV allocations; `Infinity` is the default. Allocation and restore check the extra allocation before mutation. Growth checks are conservative and include old plus prospective new buffers. Budget errors are `CacheBudgetError`; the application can release other states and retry. This is not a device-wide memory limit or a guarantee against WebKit termination.
- `canRewindCache(position)` / `rewindCache(position)` require all preceding retained window rows. The local ring retains at most 639 slots at maxSeq >= 639. `oldest` tracks physical retention independently from logical length: rewinding does not resurrect overwritten slots. The check conservatively requires the preceding 512 tokens, even where 511 would be sufficient for the next query. Reset to zero needs no old KV.
- `preparePrefix(ids, {state})` computes only the unmatched suffix and does not run the LM head. A full hit computes zero tokens.
- `prefillWithCache(ids, {state, compact, diagnostic})` matches exact token IDs, including the chat template. An identical prompt recomputes the last token to obtain its hidden state/logits, avoiding a saved-hidden-state dependency. When the shared prefix is overwritten, incompatible, or absent, it resets that state and runs full prefill. It returns the existing greedy result plus `cache` metrics (`matched`, `reused`, `computed`, `fallback`, `matchMs`, `switchMs`, `rewindMs`, `forwardAndHeadMs`, `totalMs`).
- Profile arithmetic and block-size signatures are checked by the cached helpers. Explicit low-level `forward`/`greedy` retains the old continuation semantics; prefer a fixed profile per state. Auto tuning uses a temporary state when the active state has live KV, so it cannot reset that state. A profile change can still invalidate automatic reuse. The model weights, scratch pool and compute runtime are shared; these APIs do not enable simultaneous execution on one model.
- Copy and allocation calls wait for queue completion and check WebGPU validation/OOM scopes before publishing the new record. Save, restore and clone copy only live ranges but allocate buffers of the source capacities; restore temporarily holds both target and new buffers. Switch and release timings include required queue synchronization. Pending prior queue work may contribute to timings. GPU copies do not read back to CPU.
- A JS exception during forward marks the active state invalid (no partial KV is reused). Full reset can recover logical state if the engine is otherwise healthy. Existing forward scratch/resource failure behavior is not a general device recovery mechanism: an actual device loss, uncaptured GPU error, or process termination may require reloading the model. GPU allocation failures during ordinary global-cache growth are not guaranteed recoverable by eviction. No physical GPU memory limit is inferred from tracked bytes.

## Validation

CPU/mocked GPU tests: run `node custom-webgpu-turbo/inference-state-test.mjs`. This tests actual KVCache/state APIs against a byte-copy mock with small fixture widths; transformer math and LM head are replaced with deterministic fixtures. It does not establish model numerical parity on real hardware. Existing six `*test.mjs` regression scripts were rerun. The browser test suite logic was also smoke-tested with the same simulated backend (not a WebGPU implementation).

Real GPU: serve the merged tree with the existing bundled HTTPS server, open `/custom-webgpu-turbo/inference-state-test.html`, select Wide for Mac M4 or WideDot4 for iPhone 16e, INT8, and Bundled / same server. Block 32, Fence 5, Grouping 0 and maxSeq 4096 are fixed in this page. Run once on Mac; if it passes, run once on iPhone. Save `gemma4-inference-state-report.json` (also save on failure if available). This uses one model load and continues one long reference trajectory, rather than repeatedly computing all long prompts.

The suite compares full 483-token inference with 320 reused + 163 new tokens, exact-hit handling, reference-only state switching, immutable snapshots, copies into inactive states, budget rejection, 511/512/513/638/639/640 boundaries, repeated restore after 1301 tokens, sampled KV bytes, replay logits, unsafe-prefix full prefill, changed-profile fallback and final disposal. Identical replay expects maxAbs=0; different block partitioning uses the existing phase3e parity thresholds (RMSE <= 0.01, maxAbs <= 0.15, argmax agreement except near ties). Numerical error metrics are included. Timings are wall times with completed inference/copies; HTTP/file reading is included in end-to-end latency, not an isolated compute benchmark. The page samples KV rows via readback only for diagnostics. No actual GPU tests were run in the build environment; subsequent user-device results are included in `validation/inference-state-*.json`.

## Next phase

After real Mac/iPhone validation, implement the application cache policy: persistent per-NPC prefixes and a working state, verify token-level common prefix of the full rendered prompt, choose clone vs safe rewind, evict when the configured memory budget is reached, release dead NPC states, and compare response quality after reordering prompt sections. Cordova integration and actual game performance remain to be tested. See the [Phase C Final regression results](INFERENCE-STATE-C-FINAL.md) for the completed engine release gate.
