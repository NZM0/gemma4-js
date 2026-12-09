import assert from "node:assert/strict";
import { loadBundled, RangeFile } from "../bundled-loader.js";

globalThis.GPUBufferUsage = {};
const { CorePlusW4PleShardReader } = await import("../gpu-runtime.js");
const base = new URL("https://example.invalid/project/");
const header = new TextEncoder().encode(JSON.stringify({
    "model.language_model.embed_tokens.weight": {dtype: "BF16", shape: [2, 2], data_offsets: [0, 8]}
}));
const core = new Uint8Array(8 + header.length + 8);
new DataView(core.buffer).setBigUint64(0, BigInt(header.length), true);
core.set(header, 8);
core.set([128, 63, 0, 64, 64, 64, 128, 64], 8 + header.length);
const manifest = {format: "gemma4-ple-w4-sharded-v1", complete: true, width: 8960, vocab_size: 2,
    quantization: {group_size: 32}, layout: {kind: "row_sharded_packed_then_scales", rows_per_shard: 2, packed_row_bytes: 4480, scale_row_bytes: 560},
    shards: [{file: "shard.bin", row_start: 0, row_end: 2, packed_offset: 0, scales_offset: 8960}]};
const shard = new Uint8Array(10080);
shard[4480] = 123;
const large = new Uint8Array(4 * 1024 * 1024 + 13);
large[large.length - 1] = 19;
const files = new Map([["core.safetensors", core], ["shard.bin", shard], ["large.bin", large]]);
let active = 0, peak = 0, ranges = 0, mode = "normal";
globalThis.fetch = async (url, options) => {
    const name = new URL(url).pathname.split("/").pop();
    if (name === "manifest.json") return Response.json(manifest);
    assert(files.has(name), String(url));
    const data = files.get(name);
    const match = /^bytes=(\d+)-(\d+)$/.exec(new Headers(options.headers).get("Range"));
    assert(match);
    const start = Number(match[1]), end = Number(match[2]);
    assert(end - start + 1 <= 4 * 1024 * 1024);
    ranges++;
    peak = Math.max(peak, ++active);
    await new Promise(resolve => setTimeout(resolve, 1));
    active--;
    if (mode === "200") return new Response(data, {status: 200});
    if (mode === "wrong-range") return new Response(data.slice(start, end + 1), {status: 206, headers: {"Content-Range": `bytes ${start+1}-${end}/${data.length}`}});
    if (mode === "truncated") return new Response(data.slice(start, end), {status: 206, headers: {"Content-Range": `bytes ${start}-${end}/${data.length}`}});
    return new Response(data.slice(start, end + 1), {status: 206, headers: {"Content-Range": `bytes ${start}-${end}/${data.length}`}});
};
const reader = await loadBundled(CorePlusW4PleShardReader, base);
assert.deepEqual(Array.from(await reader.bf16Rows("model.language_model.embed_tokens.weight", [1, 0])), [3, 4, 1, 2]);
const s = reader.pleBundle.fileByName.get("shard.bin");
assert.equal(new Uint8Array(await s.slice(4480, 4481).arrayBuffer())[0], 123);
const f = new RangeFile(new URL("large.bin", base), large.length);
assert.equal(new Uint8Array(await f.read(0, large.length)).at(-1), 19);
await Promise.all(Array.from({length: 12}, () => f.read(0, 8)));
assert.equal(peak, 4);
await assert.rejects(f.read(-1, 8), /Invalid file range/);
for (const bad of ["200", "wrong-range", "truncated"]) {
    mode = bad;
    await assert.rejects(f.read(0, 8), /Range response invalid|Truncated range/);
}
console.log(`PASS Reference bundled loader: actual Reference reader, BF16 rows, PLE bytes, chunked ranges, concurrency limit, invalid ranges and truncated response (${ranges} mocked requests)`);
