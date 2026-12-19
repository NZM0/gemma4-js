import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const variants = [
    "custom-webgpu-turbo/standalone-tokenizer.js",
    "custom-webgpu/standalone-tokenizer.js",
    "browser-tfjs-webgl-original/runtime/standalone-tokenizer.js",
    "browser-tfjs-webgl-distribution/runtime/standalone-tokenizer.js",
    "node-reference/src/tokenizer.js"
];

const load = name => JSON.parse(readFileSync(new URL("../tokenizer/gemma4/" + name, import.meta.url), "utf8"));
const create = Constructor => new Constructor(
    load("tokenizer.json"), load("tokenizer_config.json"), load("generation_config.json")
);

const corpus = [
    "", "hello world", "Hello, World!\n\t  123", "日本語の人狼ゲーム。私は市民だ。",
    "裁判官：今日は誰を疑う？　マックス：退屈だね。", "今日はいい天気です。\n\nこんばんは。",
    "The villagers suspect the wolf; the judge asks for evidence.",
    "나는 한국어를 말할 수 있습니다.", "你好，世界！", "مرحبا بالعالم", "नमस्ते दुनिया",
    "café cafe\u0301 naïve", "😀👨‍👩‍👧‍👦🏳️‍🌈🇯🇵", "\u0000\u0001\ufffd",
    "<bos><|turn>user\nこんにちは<turn|>\n<|turn>model", "<|think|> a + b = 1",
    "const f = (x) => x * x;\n    return f(3);",
    "https://example.com/path?a=1&b=2", "漢字ひらがなカタカナ ABC 0123",
    "A".repeat(512), "  ".repeat(512), "議論が続く。".repeat(250),
    "The debate continues and everyone has a different opinion. ".repeat(100)
];

let seed = 0x72ab125f;
for (let sample = 0; sample < 96; sample++) {
    let text = "";
    for (let i = 0; i < 30; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const range = [0x20, 0x300, 0x3040, 0x4e00, 0x1f300][seed % 5];
        text += String.fromCodePoint(range + ((seed >>> 8) % 80));
    }
    corpus.push(text);
}

const callsPath = process.env.WEREWOLF_SESSION;
if (callsPath) {
    for (const call of JSON.parse(readFileSync(callsPath, "utf8")).modelCalls) {
        corpus.push(call.system + "\n\n" + call.prompt);
    }
}

const chat = [
    { role: "user", content: "人狼は誰だと思う？" },
    { role: "assistant", content: "まだわからない。\n公開記録を確認しよう。" },
    { role: "user", content: "Why?" }
];

function results(tokenizer) {
    const rows = corpus.map(text => {
        const ids = tokenizer.encode(text);
        return { ids, decoded: tokenizer.decode(ids) };
    });
    for (const enableThinking of [false, true]) {
        for (const addGenerationPrompt of [false, true]) {
            rows.push(tokenizer.encodeChat(chat, { enableThinking, addGenerationPrompt }));
        }
    }
    rows.push([...tokenizer.stopTokenIds()]);
    return rows;
}

function digest(rows) {
    return createHash("sha256").update(JSON.stringify(rows)).digest("hex");
}

async function original(path) {
    const src = execFileSync("git", ["show", "8d22b56:" + path], { cwd: root });
    const url = "data:text/javascript;base64," + src.toString("base64");
    return (await import(url)).Gemma4Tokenizer;
}

function memory() {
    if (!global.gc) throw new Error("Run with node --expose-gc");
    global.gc();
    const { heapUsed, arrayBuffers } = process.memoryUsage();
    return { heapUsed, arrayBuffers, total: heapUsed + arrayBuffers };
}

function benchmark(tokenizer) {
    for (let i = 0; i < 2; i++) results(tokenizer);
    const start = performance.now();
    for (let i = 0; i < 3; i++) results(tokenizer);
    return (performance.now() - start) / 3;
}

const mode = process.argv[2];
if (mode === "--bench-old" || mode === "--bench-new") {
    const Constructor = mode === "--bench-old" ? await original(variants[0]) :
        (await import(new URL("../" + variants[0], import.meta.url))).Gemma4Tokenizer;
    const before = memory();
    const start = performance.now();
    const tokenizer = create(Constructor);
    const loadMs = performance.now() - start;
    const after = memory();

    console.log(JSON.stringify({
        mode, loadMs, encodeDecodeMs: benchmark(tokenizer),
        heapMiB: (after.heapUsed - before.heapUsed) / 2 ** 20,
        arrayBuffersMiB: (after.arrayBuffers - before.arrayBuffers) / 2 ** 20,
        totalMiB: (after.total - before.total) / 2 ** 20,
        digest: digest(results(tokenizer))
    }, null, 2));
    process.exit(0);
}

for (const path of variants) {
    const { Gemma4Tokenizer } = await import(new URL("../" + path, import.meta.url));
    let baseline = create(await original(path));
    const expected = results(baseline);
    baseline = null;
    memory();
    const tokenizer = create(Gemma4Tokenizer);
    assert.equal(tokenizer.describe().mergeStorage, "compact-id-table");
    assert.deepEqual(results(tokenizer), expected, path);

    // Test every merge rule in the supplied vocabulary, not only sampled texts.
    const { model } = load("tokenizer.json");
    for (let rank = 0; rank < model.merges.length; rank++) {
        const [left, right] = model.merges[rank];
        assert.equal(tokenizer.compactMerges.rank(tokenizer.vocab.get(left), tokenizer.vocab.get(right)), rank);
    }
    assert.equal(tokenizer.describe().merges, model.merges.length);
    assert.equal(tokenizer.compactMerges.bytes, (tokenizer.idToToken.length + 1) * 4 + model.merges.length * 8);
    const small = { model: { type: "BPE", vocab: { "<unk>": 0, a: 1, b: 2, ab: 3 }, merges: [["a", "b"]] } };
    const compact = new Gemma4Tokenizer(small);
    assert.deepEqual(compact.encodePiece("ab"), [3]); // rank zero
    assert.deepEqual(compact.encodePiece("abx"), [3, 0]); // unknown symbol
    small.model.merges.push(["a", "b"]);
    const fallback = new Gemma4Tokenizer(small);
    assert.equal(fallback.describe().mergeStorage, "legacy-map");
    assert.deepEqual(fallback.encodePiece("ab"), [3]);
    console.log("PASS", path, corpus.length, "texts + chat/stop/decode, all", model.merges.length, "rules, compact & fallback");
}
