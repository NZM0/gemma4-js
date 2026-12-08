# Phase C Final — ordinary inference regression (release validation)

Baseline: exact engine and profile module from `f6c1260dce97907e8cf282e3dc2d72884d3f92c2`.
Candidate: the already tested `cache-state-b1` Phase B engine, unchanged. Shared GPU runtime, readers and weights are unchanged. The two `regression-phase2-*.js` modules are test-only; the normal chat never imports them.

## Run

1. Merge this cumulative archive into the experimental gemma4-js tree. No model files are included or replaced.
2. Start `python3 serve_bundled.py` in the repository root.
3. Open `/custom-webgpu-turbo/inference-regression.html`. Use INT8, Wide on Mac, WideDot4 on iPhone. Use Bundled on both, or Local files on Mac if preferred (same source for both engines). Both engines use block 32, fence 5, grouping 0, maxSeq 4096. The Legacy arithmetic option uses these same safer block/fence settings, not the UI's default 128/0.
4. Select 2 measured runs per engine on Mac, 1 on iPhone initially; Phase 2 first. Run regression and save `gemma4-ordinary-regression-report.json`. Save even on failure. The model is loaded twice sequentially; the first device is disposed and destroyed before the second is created. No simultaneous model weights. Model loads are not timed as inference.
5. On the usual `/custom-webgpu-turbo/` chat page, use Wide or WideDot4 with INT8 and the usual model source. Send two short prompts, verify natural response, stop/regenerate/new prompt handling (Generate calls resetCache; there is no separate Reset button) and no console errors. On Mac only, also try a short prompt with default Legacy settings if desired. No need to repeat the earlier 119-item state suite.

## Measurements and acceptance

Each engine warms 32 tokens and one decode step, then resets before each measured run. The benchmark uses the normal chat compact `greedy` API, not the new state APIs. 483-token prefill and 16 identical teacher-forced single-token decode inputs are timed end-to-end, including data reads and completed compact logit readback. It checks the argmax IDs at each position, full logits at warmup and after the fixed decode sequence, state inventory, scratch lifetime, tracked buffer disposal and GPU error scopes. Timing excludes full-logit comparison and model loading. The input timing is a wrapper around inputBuffers, not a direct GPU duration; non-input wall time is an estimate, not exclusive GPU time.

`completed` and `passed` are correctness/cleanup gates. Performance is reported separately as a candidate/baseline latency ratio (lower is better). A ratio above 1.10 is REVIEW, not a proof of regression; 10% is an initial investigation threshold, not a statistical equivalence margin. Review the individual samples, input/non-input timings, device temperature and order effects. Fixed-order sequential loading and one mobile trial cannot rule out small regressions; if an important discrepancy occurs, repeat only the affected device with reversed order or more samples. Full logits are compared exactly for the same arithmetic profile. Teacher-forced decode is not free-generation performance across varying text, but holds the workload constant. Chat UI smoke test is manual. Do not infer Cordova throughput or long-session stability from this page.

## Previous validation

The three raw Phase C state reports in `validation/` each record 119 PASS, completed/passed true, zero tracked live buffers, and no validation or OOM errors. Partial prefill with 320/483 tokens reused, including clone/switch, measured 2.724x (Mac Wide), 2.811x (iPhone Wide), 2.944x (iPhone WideDot4). Same-profile full/partial logits were exact for the fixture. Complete prompt hits recompute one token for logits; the iPhone Wide 344.11x and WideDot4 313.16x figures include Safari HTTP input reads and are not generation throughput. The tests do not establish independent upstream parity, new INT4/BF16 parity, or long-term device memory safety.

Seven Node CPU/mock regression scripts passed in the candidate build. The real GPU regression results and reviewed release scope follow. The application integration is a separate subsequent step.


## Release results — 2026-12-03

| Platform / order | Baseline prefill (ms) | State engine prefill (ms) | Baseline non-input (ms) | State engine non-input (ms) | Baseline decode (ms) | State engine decode (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac Wide, candidate first | 3669.1 | 3622.9 | 2461.8 | 2470.5 | 989.2 | 994.2 |
| Mac Wide, baseline first | 3721.8 | 3641.1 | 2462.8 | 2458.1 | 977.9 | 985.1 |
| iPhone WideDot4, baseline first | 70261 | 66723 | 9780 | 9773 | 3777 | 3543 |

Raw reports:

- [Mac candidate first](../validation/ordinary-regression-mac-wide-candidate-first.json)
- [Mac baseline first](../validation/ordinary-regression-mac-wide-baseline-first.json)
- [iPhone baseline first](../validation/ordinary-regression-iphone-wide-dot4.json)

All three reports record completed/passed true, 11 PASS each, exact warm/final full logits, matching compact prefill/decode IDs, no GPU validation/OOM errors, and NO_LARGE_REGRESSION_OBSERVED. Each engine/run creates and destroys 1855 tracked buffers; peak tracked GPU bytes are identical (1,521,040,260), with zero remaining after disposal. Mac mean non-input latency changes by +0.08%, iPhone by -0.07%. The trials are limited and do not establish statistical equivalence or a speed improvement in ordinary inference. HTTP input preparation dominates the mobile browser wall time.

Manual chat smoke: user-provided iPhone Legacy INT8 bundled trace confirms successful model load, generation, user Stop, repeated Generate (same prompt, first 12 generated IDs match), stop-token termination and zero live scratch. Generate calls resetCache before each inference; no separate Reset control exists. A different-prompt manual run and optimized-profile UI smoke are not documented here. The engine benchmark covers Wide and WideDot4, not every precision/profile. The existing chat does not accumulate conversation turns or automatically reuse prefixes. Long-session stability, Cordova multi-NPC cache capacity and actual game latency remain untested in this release. No independent upstream parity test was added.

Release gate: accepted for the tested INT8 configurations. The state engine and runtime are unchanged from the tested candidate; final packaging adds reports and updates documentation only. The baseline modules remain test-only to allow reproducibility.
