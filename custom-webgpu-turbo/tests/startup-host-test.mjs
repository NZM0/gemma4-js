// Real bootstrap and actual main module, with a minimal DOM and no physical GPU.
import assert from "node:assert/strict";
import { mkdtemp, writeFile, rm, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const root = await mkdtemp(join(tmpdir(), "turbo-startup-"));
const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
const originalFetch = globalThis.fetch;
const originalError = console.error;
const errors = [];
console.error = error => errors.push(String(error));
const build = "turbo-1.0.0";
let serial = 0;

function element(value = "") {
    return {value, textContent: "", disabled: true, hidden: false, checked: false, options: [], selectedOptions: []};
}

async function until(condition) {
    for (let i = 0; i < 500; i++) {
        if (condition()) return;
        await new Promise(resolve => setTimeout(resolve, 10));
    }
    throw new Error("Bootstrap did not reach an expected terminal state");
}

async function run(entry, {gpu = true, real = false} = {}) {
    const elements = new Map();
    const get = id => {
        if (!elements.has(id)) elements.set(id, element());
        return elements.get(id);
    };
    get("model-source").value = "bundled";
    get("precision-preset").value = "auto";
    get("activation-dtype").value = "native-fp16";
    get("prefill-profile").value = "wideDot4";
    get("pf-rows").value = "16";
    const script = {
        src: real ? new URL("../bootstrap.js", import.meta.url).href : pathToFileURL(join(root, "bootstrap.js")).href,
        dataset: {entry, output: "output", status: "status", controls: "load"}
    };
    globalThis.document = {
        currentScript: script,
        getElementById: get,
        querySelector: selector => get(selector.replace(/^#/, ""))
    };
    Object.defineProperty(globalThis, "navigator", {configurable: true, value: gpu ? {gpu: {}} : {}});
    globalThis.GPUBufferUsage = {STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8};
    globalThis.location = {search: ""};
    globalThis.fetch = async () => { throw new Error("Injected tokenizer fetch failure"); };
    const source = await readFile(new URL("../bootstrap.js", import.meta.url), "utf8");
    await import("data:text/javascript;base64," + Buffer.from(source + "\n// case " + (++serial)).toString("base64"));
    await until(() => !get("load").disabled || get("status").textContent === "INIT ERROR");
    return {get};
}

try {
    await writeFile(join(root, "good.mjs"), `export const TURBO_BUILD = ${JSON.stringify(build)};`);
    await writeFile(join(root, "old.mjs"), `export const TURBO_BUILD = "old";`);
    await writeFile(join(root, "bad.mjs"), `import "./absent-dependency.mjs";`);
    let r = await run("./good.mjs");
    assert.equal(r.get("load").disabled, false);
    assert.equal(r.get("status").textContent, "IDLE");
    r = await run("./old.mjs");
    assert.equal(r.get("load").disabled, true);
    assert.match(r.get("output").textContent, /Entry build mismatch/);
    r = await run("./bad.mjs");
    assert.equal(r.get("load").disabled, true);
    assert.match(r.get("output").textContent, /INITIALIZATION FAILED/);
    assert.match(r.get("output").textContent, /absent-dependency/);
    r = await run("./good.mjs", {gpu: false});
    assert.match(r.get("output").textContent, /WebGPU unavailable/);
    assert.equal(r.get("load").disabled, true);
    r = await run("./main.js", {real: true});
    assert.equal(r.get("load").disabled, false);
    assert.equal(r.get("status").textContent, "IDLE");
    assert.match(r.get("output").textContent, /WGSL Turbo turbo-1\.0\.0 — build verified/);
    assert.match(r.get("output").textContent, /Standalone tokenizer load failed/);
    assert.equal(r.get("local-source-fields").hidden, true);
    assert.equal(r.get("bundled-source-fields").hidden, false);
    console.log("PASS actual bootstrap: verified entry, stale entry, missing dependency, unavailable WebGPU, real main initialization and Bundled UI, recoverable tokenizer failure (mock DOM; no real browser/GPU).");
} finally {
    console.error = originalError;
    globalThis.fetch = originalFetch;
    if (originalNavigator) Object.defineProperty(globalThis, "navigator", originalNavigator);
    await rm(root, {recursive: true, force: true});
}
