# Compact standalone BPE tokenizer

Upstream base: 8d22b56 (WGSL Turbo 1.1.0 / Reference 1.0.1).

The tokenizer now retains only the normalizer and model-type metadata from the
parsed tokenizer JSON, rather than retaining its original vocabulary object
and merge arrays. The vocabulary lookup and token-to-text array are built
without an intermediate Object.entries tuple array.

For the bundled Gemma 4 vocabulary, the BPE merge table groups rules by the
left token ID (CSR-style offsets), storing each right ID and original rank as
an exactly representable integer in a Float64Array. Lookup uses binary search
within one group. Token ID 0 and merge rank 0 remain valid. The fast encoding
path uses token IDs until all possible merges have been applied. The original
BPE order and tie-breaking are unchanged. Nonstandard vocabularies (including
duplicate rules, ambiguous IDs or added-token remapping) retain the previous
string-keyed Map algorithm. No tokenizer data files or model weights change.

The standalone files in Turbo, Reference, both WebGL implementations and
Node-reference are updated independently, preserving each loader and its
existing public encode/decode/chat/stop-token behavior. Internal fields
`json`, `model` and `mergeRanks` are now compact representations; callers
should use the tokenizer methods rather than accessing the original raw JSON
through them. The `describe()` method exposes `mergeStorage` and
`mergeTableBytes`. The Turbo engine build identity is intentionally unchanged
because no GPU runtime or arithmetic was modified.

## Host verification

Run from the repository root using Node with the original 8d22b56 commit still
available in the local Git history:

```sh
node --expose-gc tools/tokenizer-memory-test.mjs
node --expose-gc tools/tokenizer-memory-test.mjs --bench-old
node --expose-gc tools/tokenizer-memory-test.mjs --bench-new
node custom-webgpu-turbo/tests/release-host-test.mjs
```

Optional: set WEREWOLF_SESSION to a local game-session JSON file to add its
actual model inputs to the test and benchmark. No session content is transmitted
or bundled. Reports give aggregate measurements only.

Measured with Node 24.24.0 on the review host, using 131 texts (119 generated
examples plus 12 recorded game prompts), chat, decoding and stop-token tests:

| Measurement | Original | Compact |
|---|---:|---:|
| Retained JS heap delta | 147.15 MiB | 17.00 MiB |
| Retained ArrayBuffer delta | 0 MiB | 4.93 MiB |
| Sum of above | 147.15 MiB | 21.93 MiB |
| Tokenizer initialization | 1306 ms | 1071 ms |
| Corpus encode/decode (mean of 3, after warmup) | 2549 ms | 339 ms |

Both variants produced identical result digests. Across all five runtime
copies, each was compared with its own original implementation and every
514,906 merge rank was checked. Synthetic compact and legacy fallback cases
also passed. Existing Turbo release (146 shader hashes), reliability (74
cases), startup and Reference host tests passed.

These measurements are retained memory after explicit host GC, not peak parse
memory, total process footprint or physical GPU memory. No physical iPhone or
real WebGPU arithmetic test was performed; the actual JavaScriptCore memory
and speed improvements must be measured on device. The compact rule table
uses 5,167,828 bytes. No GPU weight precision or game prompt was changed.
