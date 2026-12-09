import { resolvePrecisionPreset, requiresShaderF16 } from "./precision-config.js";
import { assertTurboBuild, TURBO_RELEASE } from "./build-info.js";
import { applyPrefillProfile, tunePrefillProfile } from "./prefill-profile.js";
import { loadBundled } from "./bundled-loader.js";
import { TurboHeadReader } from "./head-reader.js";
import { GPUProfiler } from "./gpu-runtime.js";
import {
    CorePlusRemoteW4PleReader,
    CorePlusW4PleShardReader
} from "./gpu-runtime.js";

import {
    Gemma4WebGPU
} from "./gemma4-webgpu.js";

import {
    Gemma4Tokenizer
} from "./standalone-tokenizer.js";

export const TURBO_BUILD = TURBO_RELEASE;

// Fail before any UI handler or tokenizer/model fetch is installed.
assertTurboBuild();

const profileRequested = new URLSearchParams(location.search).get("profile") === "1";
const $ = selector => document.querySelector(selector);
const output = $("#output");
const responseEl = $("#response");
const reasoningEl = $("#reasoning");
const reasoningWrapEl = $("#reasoning-wrap");
const statusEl = $("#status");
const prefillEl = $("#prefill");
const decodeEl = $("#decode");
const tpsEl = $("#tps");
const tokenizerStatusEl = $("#tokenizer-status");
const tokenCounterEl = $("#token-counter");
const loadBtn = $("#load");
const generateBtn = $("#generate");
const stopBtn = $("#stop");

let model = null;
let activeDevice = null;
let adapterIdentity = null;
let autoSession = null;
let tokenizer = null;
let reader = null;

function syncSourceUi() {
    const mode = $("#model-source")?.value ?? "local";
    const local = $("#local-source-fields");
    const remote = $("#remote-source-fields");

    if (local) {
        local.hidden = mode !== "local";
    }

    $("#bundled-source-fields").hidden = mode !== "bundled";

    if (remote) {
        remote.hidden = mode !== "remote" && mode !== "remote-turbo";
        $("#remote-turbo-fields").hidden = mode !== "remote-turbo";
        $("#remote-bf16-fields").hidden = mode !== "remote";
    }
}

let stopRequested = false;

function log(...items) {
    output.textContent += items.join(" ") + "\n";

    output.scrollTop = output.scrollHeight;
}

function setStatus(value) {
    statusEl.textContent = value;
}

function fmtBytes(n) {
    if (n >= 1024 ** 3) {
        return (n / 1024 ** 3).toFixed(2) + " GiB";
    }

    if (n >= 1024 ** 2) {
        return (n / 1024 ** 2).toFixed(2) + " MiB";
    }

    return (n / 1024).toFixed(1) + " KiB";
}

function estimate(header) {
    let q = 0;

    for (const [name, tensor] of Object.entries(header)) {
        if ((
            name.includes("model.language_model.layers.")
            || name.startsWith("model.language_model.per_layer_model_projection.")
        )
            &&
            (name.endsWith(".weight_packed") || name.endsWith(".weight_scale"))
        ) {
            q += tensor.data_offsets[1] - tensor.data_offsets[0];
        }
    }

    const emb = header["model.language_model.embed_tokens.weight"];
    const lm = emb ? emb.data_offsets[1] - emb.data_offsets[0] : 0;

    return {
        q,
        lm,
        total: q + lm,
    };
}

async function requestAdapter() {
    if (!navigator.gpu) {
        throw new Error("WebGPU unavailable. Use HTTPS or localhost with a WebGPU-capable browser.");
    }

    const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
    });

    if (!adapter) {
        throw new Error("No WebGPU adapter.");
    }

    return adapter;
}

async function requestGPU(adapter, precision) {
    const info = adapter.info;
    adapterIdentity = info ? [info.vendor, info.architecture, info.device, info.description].join("|") : "";
    autoSession = null;
    const timestampSupported = adapter.features.has("timestamp-query");
    const device = await adapter.requestDevice({
        requiredFeatures: [
            ...(profileRequested && timestampSupported ? ["timestamp-query"] : []),
            ...(requiresShaderF16(precision) ? ["shader-f16"] : [])
        ],
    });
    if (profileRequested) log("GPU profiling:", timestampSupported ? "timestamp-query enabled" : "unsupported; normal generation only");

    device.lost.then(info => log("DEVICE LOST:", info.message));
    device.addEventListener("uncapturederror", event => {
        log("GPU ERROR:", event.error.message);
    });

    return device;
}

async function loadTokenizer() {
    tokenizerStatusEl.textContent = "LOADING";

    tokenizer = await Gemma4Tokenizer.fromDirectory("../tokenizer/gemma4");

    tokenizerStatusEl.textContent = "READY";

    log("Standalone tokenizer:", JSON.stringify(tokenizer.describe()));
}


function splitReasoningOutput(rawText, plainText) {
    const thoughtStart = "<|channel>thought\n";
    const channelEnd = "<channel|>";
    const thoughtIndex = rawText.indexOf(thoughtStart);

    if (thoughtIndex < 0) {
        return {
            reasoning: "",
            answer: plainText,
        };
    }

    const bodyStart = thoughtIndex + thoughtStart.length;
    const end = rawText.indexOf(channelEnd, bodyStart);

    if (end < 0) {
        return {
            reasoning: rawText.slice(bodyStart),
            answer: "",
        };
    }

    const reasoning = rawText.slice(bodyStart, end);
    const tailIdsText = rawText.slice(end + channelEnd.length);

    const cleanedAnswer = tailIdsText
        .replace(/^<\|channel>final\n/u, "")
        .replace(/<channel\|>$/u, "")
        .trimStart();

    return {
        reasoning,
        answer: cleanedAnswer || plainText,
    };
}

$("#model-source").onchange = syncSourceUi;

syncSourceUi();

function syncPrecisionUi() {
    $("#precision-custom").hidden = $("#precision-preset").value !== "custom";
    const act = $("#activation-dtype").value;
    for (const option of $("#projection-dtype").options) {
        option.disabled = option.value === "int8" ? act !== "int8" : option.value === "fp16" && act === "int8";
    }
    if ($("#projection-dtype").selectedOptions[0]?.disabled) $("#projection-dtype").value = "fp32";
    for (const id of ["#projection-multiplication", "#projection-accumulation"]) {
        const control = $(id);
        control.disabled = act === "int8" || $("#projection-dtype").value === "int8";
        if (control.disabled) control.value = "fp32";
    }
}
for (const id of ["#precision-preset", "#kv-dtype", "#activation-dtype", "#projection-dtype"]) $(id).onchange = syncPrecisionUi;
syncPrecisionUi();

function selectedPrecision(adapter) {
    const {preset, precision} = resolvePrecisionPreset($("#precision-preset").value, adapter.features.has("shader-f16"), {
        kvCacheDtype: $("#kv-dtype").value,
        attentionDtype: $("#attention-operand").value,
        attentionMultiplication: $("#attention-multiplication").value,
        attentionAccumulation: $("#attention-accumulation").value,
        activationDtype: $("#activation-dtype").value,
        projectionDtype: $("#projection-dtype").value,
        projectionMultiplication: $("#projection-multiplication").value,
        projectionAccumulation: $("#projection-accumulation").value,
        projectionStorage: "native"
    });
    log("Selected precision:", preset);
    return {...precision, integerDot: $("#integer-dot").value};
}

log("WGSL Turbo", TURBO_RELEASE, "— build verified");

$("#clear").onclick = () => {
    output.textContent = "";
};

loadBtn.onclick = async () => {
    loadBtn.disabled = true;

    generateBtn.disabled = true;

    setStatus("LOADING");

    try {
        assertTurboBuild();
        const adapter = await requestAdapter();
        const precision = selectedPrecision(adapter);
        $("#precision-capability").textContent = `shader-f16: ${adapter.features.has("shader-f16") ? "supported" : "unavailable"}. Precision is fixed until the next preload.`;
        if (!tokenizer) {
            await loadTokenizer();
        }

        model?.dispose();
        model = null;
        reader = null;
        activeDevice?.destroy();
        activeDevice = null;
        const sourceMode = $("#model-source").value;
        const bits = sourceMode === "remote" ? 0 : Number($(sourceMode === "remote-turbo" ? "#remote-head-bits" : sourceMode === "bundled" ? "#bundled-head-bits" : "#head-bits").value);
        let headReader=null;
        if (bits && sourceMode === "local") {
            const files=Array.from($("#turbo-directory").files);
            let manifestFile;
            for(const file of files.filter(f=>f.name==="manifest.json")) {
                const m=JSON.parse(await file.text());
                if(m.format==="gemma4-turbo-head-v1") { manifestFile=file; break; }
            }
            if(!manifestFile) throw new Error("Select turbo-distribution directory");
            const root=manifestFile.webkitRelativePath.slice(0,-"manifest.json".length);
            const map=new Map(files.filter(f=>f.webkitRelativePath.startsWith(root)).map(f=>[f.webkitRelativePath.slice(root.length),f]));
            headReader=new TurboHeadReader(JSON.parse(await manifestFile.text()),map,bits);
        }

        if (sourceMode === "bundled") {
            ({ reader, headReader } = await loadBundled(bits));
        } else if (sourceMode === "remote-turbo") {
            const base = new URL($("#remote-turbo-url").value.trim().replace(/\/+$/, "") + "/");
            if (base.protocol !== "https:") throw new Error("Remote Turbo requires HTTPS.");
            ({ reader, headReader } = await loadBundled(bits, base));
        } else if (sourceMode === "remote") {
            const baseUrl = $("#remote-base-url").value.trim();

            if (!baseUrl || baseUrl.includes("<")) {
                throw new Error(
                    "Set the remote model base URL (for example a Hugging Face resolve/main URL)."
                );
            }

            reader = await CorePlusRemoteW4PleReader.fromBaseUrl(baseUrl);
        } else {
            const coreFile = headReader ? headReader.files.get("core-no-head.safetensors") : $("#core-file").files[0];
            const pleFiles = Array.from($("#ple-shard-directory").files ?? []);

            if (!coreFile) {
                throw new Error("Select core.safetensors.");
            }

            if (pleFiles.length === 0) {
                throw new Error("Select the webgpu-distribution/ple-w4 directory.");
            }

            const manifestCandidates = pleFiles.filter(file => file.name === "manifest.json");

            if (manifestCandidates.length === 0) {
                throw new Error(
                    "PLE directory does not contain manifest.json. Select webgpu-distribution/ple-w4/."
                );
            }

            let manifestFile = null;

            for (const candidate of manifestCandidates) {
                try {
                    const manifest = JSON.parse(await candidate.text());

                    if (manifest.format === "gemma4-ple-w4-sharded-v1" && manifest.complete === true) {
                        manifestFile = candidate;

                        break;
                    }
                } catch {
                        // Keep searching if an unrelated JSON file is present.
                }
            }

            if (!manifestFile) {
                throw new Error(
                    "No complete Gemma 4 PLE W4 manifest was found in the selected directory."
                );
            }

            const shardFiles = pleFiles.filter(file => file.name.endsWith(".bin"));

            reader = await CorePlusW4PleShardReader.fromFiles(coreFile, manifestFile, shardFiles);
        }

        const size = estimate(reader.header);
        if(headReader) { size.lm=headReader.chunks.reduce((n,c)=>n+c.packed_bytes+c.scales_bytes,0); size.total=size.q+size.lm; }

        log("");

        log("========================================");

        log("CUSTOM WEBGPU / LOCAL + REMOTE DISTRIBUTION");

        log("build          :", TURBO_RELEASE);

        log("========================================");

        log("");

        log("[runtime dependencies]");

        log("Transformers.js: NONE");

        log("ONNX Runtime   : NONE");

        log("Web ML runtime : NONE");

        log("Tokenizer      : standalone JS");

        log("Model backend  : custom WebGPU/WGSL");

        log("");

        log("[model sources]");

        log("source mode    :", $("#model-source").value);

        if (sourceMode === "bundled" || sourceMode === "remote-turbo") {
            log("CORE           : bounded HTTP ranges");
            log("PLE            : bounded row ranges / no whole-shard cache");
        } else if (sourceMode === "remote") {
            log("CORE           : remote core.safetensors / cached range chunks");

            log("PLE            : remote W4 shards / Browser Cache");
        } else {
            log("CORE           :",headReader ? "local core-no-head.safetensors" : "local core.safetensors");

            log("PLE            : local full signed W4 shard set");
        }

        log("");

        log("[resident GPU weight estimate]");

        log("W4A16 linears:", fmtBytes(size.q));

        log("tied LM head :",headReader ? `INT${headReader.bits}` : "BF16",fmtBytes(size.lm));

        log("total        :", fmtBytes(size.total));

        const device = await requestGPU(adapter, precision);
        activeDevice = device;

        log("");

        log("[WebGPU limits]");

        log("maxBufferSize:", fmtBytes(Number(device.limits.maxBufferSize)));

        const t0 = performance.now();
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        try {
            model = new Gemma4WebGPU(
                device,
                reader,
                {
                    maxSeq: Number($("#max-seq").value),
                    ...precision,
                    headReader,
                    embeddingGather: $("#embedding-gather").checked,

                    lmChunkRows: Number($("#lm-chunk").value),

                    log,
                }
            );


            model.ops.fusionEnabled = new URLSearchParams(location.search).get("fusion") !== "off";
            log("paired projection fusion:", model.ops.fusionEnabled ? "ON" : "OFF");
            model.ops.vectorEnabled = new URLSearchParams(location.search).get("vector") !== "off";
            log("packed vector kernels:", model.ops.vectorEnabled ? "ON" : "OFF");
            await model.load();
        } finally {
            const validation = await device.popErrorScope();
            const memory = await device.popErrorScope();
            if (validation || memory) throw new Error([validation, memory].filter(Boolean).map(e => e.message).join(" / "));
        }
        log("Mixed precision:", JSON.stringify(model.precisionSummary()));
        if (!headReader && model.activationDtype !== "fp32") log("BF16 head arithmetic remains FP32; Body/PLE use selected precision.");

        await device.queue.onSubmittedWorkDone();

        log("");

        log("preload time:", ((performance.now() - t0) / 1000).toFixed(2), "s");

        setStatus("READY");

        generateBtn.disabled = false;
    } catch (error) {
        console.error(error);

        log("ERROR:", error.stack ?? error.message ?? String(error));

        setStatus("ERROR");

        model?.dispose();

        model = null;
        reader = null;
        activeDevice?.destroy();
        activeDevice = null;
    } finally {
        loadBtn.disabled = false;
    }
};

function syncPrefillUi() {
    const custom = $("#prefill-profile").value === "custom";
    $("#prefill-custom").hidden = !custom;
    const compatible = Number($("#pf-rows").value) === 16;
    for (const id of ["#pf-fusion", "#pf-tile", "#pf-dot"]) $(id).disabled = !compatible;
}
$("#prefill-profile").onchange = syncPrefillUi;
$("#pf-rows").onchange = syncPrefillUi;
syncPrefillUi();

async function configurePrefill(inputIds) {
    const mode = $("#prefill-profile").value;
    if (mode === "custom") {
        const rows = Number($("#pf-rows").value);
        await applyPrefillProfile(model, "wide", {
            rows,
            fusion: rows === 16 && $("#pf-fusion").checked,
            tile: rows === 16 ? $("#pf-tile").value : "standard",
            dot4: rows === 16 && $("#pf-dot").checked,
            block: Number($("#pf-block").value),
            fence: Number($("#pf-fence").value),
            grouping: Number($("#pf-group").value)
        });
    } else if (mode === "auto") {
        // Cache only a device/browser-specific choice; no model state is persisted.
        const key = "gemma4-prefill-turbo-1.1.0:" + JSON.stringify([navigator.userAgent, adapterIdentity, model.headReader?.bits ?? 0, model.kvCacheDtype, model.attentionDtype, model.activationDtype, model.projectionDtype, model.ops.nativeIntegerDot, model.projectionStorage, model.ops.projectionMath, model.ops.attentionMath, model.embeddingGather]);
        const persistent = Boolean(adapterIdentity && adapterIdentity.replace(/\|/g, ""));
        let selected = autoSession;
        if (persistent && !selected) {
            try { selected = localStorage.getItem(key); } catch (_) {}
        }
        if ($("#pf-retune").checked) selected = null;
        if (!["wide", "dot4", "wideDot4"].includes(selected)) {
            if (inputIds.length < 32) {
                await applyPrefillProfile(model, "wide");
                log("Auto: prompt too short for tuning; using Wide for this request.");
                return;
            }
            setStatus("TUNING");
            selected = (await tunePrefillProfile(model, inputIds, log)).mode;
            autoSession = selected;
            if (persistent) { try { localStorage.setItem(key, selected); } catch (_) {} }
            $("#pf-retune").checked = false;
            setStatus("GENERATING");
        } else {
            await applyPrefillProfile(model, selected);
        }
    } else {
        await applyPrefillProfile(model, mode);
    }
    log("Prefill profile:", JSON.stringify(model.prefillProfile));
    log("Loaded precision:", JSON.stringify(model.precisionSummary()));
}

generateBtn.onclick = async () => {
    if (!model || !tokenizer) {
        return;
    }

    const prompt = $("#prompt").value.trim();

    if (!prompt) {
        return;
    }

    const maxNewTokens = Number($("#max-new-tokens").value);
    const maxSeq = model.maxSeq;

    stopRequested = false;

    generateBtn.disabled = true;
    loadBtn.disabled = true;

    stopBtn.disabled = false;

    setStatus("GENERATING");

    responseEl.textContent = "";

    reasoningEl.textContent = "";

    reasoningWrapEl.hidden = true;

    tokenCounterEl.textContent = "0 tokens";

    let profiler = null;

    try {
        model.resetCache();
        if (profileRequested && model.device.features.has("timestamp-query")) profiler = new GPUProfiler(model.device);
        const {
            rendered,
            ids: inputIds,
        } = tokenizer.encodeChat(
            [
                {
                    role: "user",
                    content: prompt,
                }
            ],
            {
                addGenerationPrompt: true,
                enableThinking: $("#enable-thinking").checked,
            }
        );

        log("");

        log("========================================");

        log("GENERATION");

        log("========================================");

        log("prompt:", JSON.stringify(prompt));

        log("rendered:", JSON.stringify(rendered));

        log("input ids:", JSON.stringify(inputIds));

        if (inputIds.length >= maxSeq) {
            throw new Error(
                `Prompt length ${inputIds.length} exceeds KV-cache capacity ${maxSeq}.`
            );
        }

        await configurePrefill(inputIds);
        if (stopRequested) { setStatus("STOPPED"); return; }

        const stopIds = tokenizer.stopTokenIds();

        log("stop ids:", JSON.stringify(Array.from(stopIds)));

        const generated = [];
        const decodeTimes = [];
        const stageTimes = [];
        const profiles = [];

        let t0 = performance.now();
        let result = await model.greedy(inputIds, 0, { diagnostic: $("#diagnostic").checked, compact: true });

        const prefillMs = performance.now() - t0;

        prefillEl.textContent = `${prefillMs.toFixed(1)} ms`;

        let nextId = result.nextTokenId;

        log(
            `[prefill] ${inputIds.length} tokens`
        );

        log("  next token:", nextId);

        log(
            "  time      :",
            `${prefillMs.toFixed(2)} ms`
        );

        log("  cache     :", JSON.stringify(model.cacheSummary()));
        log("  scratch   :", JSON.stringify(model.ops.scratch.summary()));

        for (let step = 0; step < maxNewTokens; step++) {
            if (stopRequested) {
                log("Stopped by user.");

                break;
            }

            if (stopIds.has(nextId)) {
                log(
                    `Stop token reached: ${nextId}`
                );

                break;
            }

            generated.push(nextId);

            const text = tokenizer.decode(
                generated,
                {
                    skipSpecialTokens: true,
                }
            );

            const rawText = tokenizer.decode(
                generated,
                {
                    skipSpecialTokens: false,
                }
            );

            const separated = splitReasoningOutput(rawText, text);

            reasoningWrapEl.hidden = separated.reasoning.length === 0;

            reasoningEl.textContent = separated.reasoning;

            responseEl.textContent = separated.answer;

            tokenCounterEl.textContent = `${generated.length} tokens`;

            await new Promise(resolve => requestAnimationFrame(resolve));

            if (generated.length >= maxNewTokens) {
                break;
            }

            const absolutePosition = inputIds.length + generated.length - 1;

            if (absolutePosition >= maxSeq) {
                log("KV-cache capacity reached.");

                break;
            }

            const measure = profiler && decodeTimes.length >= 2 && profiles.length < 8;
            if (measure) profiler.start();
            t0 = performance.now();
            try {
                result = await model.greedy([nextId], absolutePosition, { compact: true });
            } finally {
                if (measure) profiler.stop();
            }
            const decodeMs = performance.now() - t0;
            if (measure) {
                const sample = await profiler.collect();
                profiles.push({...sample, decodeMs, position: absolutePosition});
                log("[GPU sample]", JSON.stringify(profiles.at(-1)));
            }

            decodeTimes.push(decodeMs);
            if(result.timing) stageTimes.push(result.timing);

            nextId = result.nextTokenId;

            const avg = decodeTimes.reduce((a, b) => a + b, 0) / decodeTimes.length;

            decodeEl.textContent = `${avg.toFixed(1)} ms`;

            tpsEl.textContent = (1000 / avg).toFixed(1);
        }

        if (profiles.length) {
            const average = key => profiles.reduce((sum, sample) => sum + sample[key], 0) / profiles.length;
            const aggregate = key => Object.fromEntries([...new Set(profiles.flatMap(s => Object.keys(s[key])))].map(name => [name, profiles.reduce((sum, s) => sum + (s[key][name] ?? 0), 0) / profiles.length]));
            log("GPU PROFILE SUMMARY:", JSON.stringify({samples: profiles.length, meanDecodeMs: average("decodeMs"), meanPassSumMs: average("totalMs"), meanGpuSpanMs: average("spanMs"), meanPasses: average("passes"), meanZeroPasses: average("zeroPasses"), groupsMs: aggregate("groups"), kernelsMs: aggregate("kernels")}));
            log("Profile timings are instrumented; ordinary throughput is not directly comparable.");
        }
        log("optimizations:", JSON.stringify(model.ops.optimizationSummary()));
        if(stageTimes.length) {
            const mean=key=>stageTimes.reduce((sum,t)=>sum+t[key],0)/stageTimes.length;
            log("decode timing (host, not isolated GPU):",JSON.stringify({forwardHostMs:mean("forwardHostMs"),headAndQueueWaitMs:mean("headAndQueueWaitMs")}));
        }
        const finalText = tokenizer.decode(
            generated,
            {
                skipSpecialTokens: true,
            }
        );

        log("");

        log("========================================");

        log("RESULT");

        log("========================================");

        log("generated ids:", JSON.stringify(generated));

        log("text:", JSON.stringify(finalText));

        if (decodeTimes.length > 0) {
            const avg = decodeTimes.reduce((a, b) => a + b, 0) / decodeTimes.length;

            log(
                "avg decode:",
                `${avg.toFixed(2)} ms/token`
            );

            log(
                "throughput:",
                `${(1000 / avg).toFixed(2)} tokens/s`
            );
        }

        setStatus(stopRequested ? "STOPPED" : "DONE");
    } catch (error) {
        console.error(error);

        log("ERROR:", error.stack ?? error.message ?? String(error));

        setStatus("ERROR");
    } finally {
        profiler?.dispose();
        generateBtn.disabled = false;
        loadBtn.disabled = false;

        stopBtn.disabled = true;
    }
};

stopBtn.onclick = () => {
    stopRequested = true;

    setStatus("STOPPING");
};

try {
    await loadTokenizer();
} catch (error) {
    console.error(error);

    tokenizerStatusEl.textContent = "ERROR";

    log("Standalone tokenizer load failed:", error.message);

    log("Prepare it with:");

    log("python python/prepare_step10_20_standalone.py <model-directory>");
}

// Bootstrap enables Preload only after this module has completed successfully.
