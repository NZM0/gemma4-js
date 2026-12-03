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
    const config = resolvePrefillProfile(profile, overrides);
    const ops = model.ops;
    const variant = config.dot4 ? (config.tile === "wide" ? "wideDot4" : "dot4") : config.tile === "wide" ? "wide" : null;

    await ops.preparePrefillTile(config.rows);
    if (config.fusion) await ops.preparePrefillGate();
    if (variant) await ops.preparePrefillVariant(variant);

    ops.setPrefillTile(config.rows);
    ops.setPrefillVariant(variant);
    ops.setPrefillGate(config.fusion);
    model.prefillBlockSize = config.block;
    model.prefillFenceEvery = config.fence;
    model.prefillPassLimit = config.grouping;
    model.prefillProfile = {...config, profile};
    return model.prefillProfile;
}

// Opt-in tuning. Use the same 32 valid IDs and compare compute-only wall times.
// No CPU embedding/PLE cache and no new KV-cache semantics are introduced.
export async function tunePrefillProfile(model, ids, log = () => {}) {
    if (ids.length < 32 || model.maxSeq < 32) throw new Error("Auto tuning needs 32 valid tokens");
    const tokens = ids.slice(0, 32);
    const modes = ["wide", "dot4", "wideDot4"];
    const samples = Object.fromEntries(modes.map(mode => [mode, []]));
    async function sample(mode, record) {
        await applyPrefillProfile(model, mode);
        model.resetCache();
        const hidden = await model.forwardBlock(tokens, 0, {measureCompute: true});
        hidden.destroy();
        const ms = model.lastBlockComputeMs;
        if (!Number.isFinite(ms) || ms <= 0) throw new Error("Invalid tuning measurement");
        if (record) samples[mode].push(ms);
    }
    try {
        for (const mode of modes) await sample(mode, false);
        for (const order of [modes, [...modes].reverse(), modes]) {
            for (const mode of order) await sample(mode, true);
        }
        const scores = modes.map(mode => ({mode, ms: [...samples[mode]].sort((a, b) => a - b)[1]})).sort((a, b) => a.ms - b.ms);
        log("Auto tuning: " + JSON.stringify({samples, scores}));
        await applyPrefillProfile(model, scores[0].mode);
        return {mode: scores[0].mode, samples, scores};
    } finally {
        model.resetCache();
    }
}
