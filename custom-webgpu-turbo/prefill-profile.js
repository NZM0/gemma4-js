// Stable public configuration for the existing Turbo engine. No model format changes.
export const PREFILL_PROFILES = Object.freeze({
    legacy: Object.freeze({rows: 8, fusion: false, tile: "standard", dot4: false, block: 128, fence: 0, grouping: 0}),
    wide: Object.freeze({rows: 16, fusion: true, tile: "wide", dot4: false, block: 32, fence: 5, grouping: 0}),
    dot4: Object.freeze({rows: 16, fusion: true, tile: "standard", dot4: true, block: 32, fence: 5, grouping: 0}),
    wideDot4: Object.freeze({rows: 16, fusion: true, tile: "wide", dot4: true, block: 32, fence: 5, grouping: 0})
});

export function resolvePrefillProfile(profile, overrides = {}) {
    if (!Object.hasOwn(PREFILL_PROFILES, profile)) throw new Error("Unknown prefill profile: " + profile);
    const config = {...PREFILL_PROFILES[profile], ...overrides};
    if (![8, 16, 32].includes(config.rows) || ![16, 32, 64, 128].includes(config.block) ||
        ![0, 5, 10, 15].includes(config.fence) || ![0, 4, 32].includes(config.grouping) ||
        !["standard", "wide"].includes(config.tile) || typeof config.fusion !== "boolean" || typeof config.dot4 !== "boolean") {
        throw new Error("Invalid prefill configuration");
    }
    if (config.rows !== 16 && (config.fusion || config.dot4 || config.tile !== "standard")) {
        throw new Error("Fusion, Wide and Dot4 require 16-row tiles");
    }
    return config;
}

// Call only while idle, after outstanding GPU work has finished. No cache reset is implicit.
export async function applyPrefillProfile(model, profile, overrides = {}) {
    const apply = () => applyPrefillProfileUnlocked(model, profile, overrides);
    return model._exclusive ? model._exclusive(apply) : apply();
}

async function applyPrefillProfileUnlocked(model, profile, overrides = {}) {
    const config = resolvePrefillProfile(profile, overrides);
    const ops = model.ops;
    const variant = config.dot4 ? (config.tile === "wide" ? "wideDot4" : "dot4") : config.tile === "wide" ? "wide" : null;

    await ops.preparePrefillTile(config.rows);
    if (config.fusion) await ops.preparePrefillGate();
    if (variant) await ops.preparePrefillVariant(variant);

    if (ops.prepareMixedTile) await ops.prepareMixedTile(config.rows, variant ? ops.prefillVariants.get(variant).config : null);
    ops.setPrefillTile(config.rows);
    ops.setPrefillVariant(variant);
    ops.setPrefillGate(config.fusion);
    model.prefillBlockSize = config.block;
    model.prefillFenceEvery = config.fence;
    model.prefillPassLimit = config.grouping;
    model.prefillProfile = {...config, profile};
    return model.prefillProfile;
}

// Opt-in tuning. Isolate the benchmark from a live inference state. Kernel
// changes may invalidate reuse of old states; cached prefill checks signatures.
export async function tunePrefillProfile(model, ids, log = () => {}) {
    const managed = Boolean(model._states && model._exclusive);
    const tune = () => tuneUnlocked(model, ids, log, managed);
    return managed ? model._exclusive(tune) : tune();
}

async function tuneUnlocked(model, ids, log, managed) {
    if (ids.length < 32 || model.maxSeq < 32) throw new Error("Auto tuning needs 32 valid tokens");
    const tokens = ids.slice(0, 32);
    const modes = ["wide", "dot4", "wideDot4"];
    const samples = Object.fromEntries(modes.map(mode => [mode, []]));
    const original = managed ? model.activeState : null;
    let temporary = null;
    const reset = () => managed ? model._resetActiveCache() : model.resetCache();
    async function sample(mode, record) {
        await applyPrefillProfileUnlocked(model, mode);
        reset();
        const hidden = await (managed ? model._trackedBlock(tokens, 0, {measureCompute: true}) : model.forwardBlock(tokens, 0, {measureCompute: true}));
        hidden.destroy();
        const ms = model.lastBlockComputeMs;
        if (!Number.isFinite(ms) || ms <= 0) throw new Error("Invalid tuning measurement");
        if (record) samples[mode].push(ms);
    }
    if (managed) {
        model._assertLoaded();
        const current = model._states.active;
        if (current.tokens.length || !current.valid) {
            temporary = await model._states.create();
            try {
                await model._states.activate(temporary);
            } catch (error) {
                await model._states.release(temporary);
                throw error;
            }
        }
    }
    try {
        for (const mode of modes) await sample(mode, false);
        for (const order of [modes, [...modes].reverse(), modes]) {
            for (const mode of order) await sample(mode, true);
        }
        const scores = modes.map(mode => ({mode, ms: [...samples[mode]].sort((a, b) => a - b)[1]})).sort((a, b) => a.ms - b.ms);
        log("Auto tuning: " + JSON.stringify({samples, scores}));
        await applyPrefillProfileUnlocked(model, scores[0].mode);
        return {mode: scores[0].mode, samples, scores};
    } finally {
        if (temporary) {
            await model._states.activate(original);
            await model._states.release(temporary);
        } else reset();
    }
}

export const TURBO_BUILD = "turbo-1.1.0";
