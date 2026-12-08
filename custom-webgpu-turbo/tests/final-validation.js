// Release validation shares the production precision definitions.
export const FINAL_SUITES = Object.freeze({
    mac: ["reference", "native8", "nativeTile8"],
    iphone: ["native8", "nativeTile8"]
});

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

export function sameIds(a, b) {
    return a.length === b.length && a.every((id, i) => id === b[i]);
}

export function checkPrecision(actual, expected, bits) {
    for (const name of ["activationDtype", "projectionDtype", "kvCacheDtype", "attentionDtype"]) {
        assert(actual[name] === expected[name], `Unexpected actual ${name}: ${actual[name]}`);
    }
    if (expected.projectionStorage) {
        assert(actual.projectionStorage === expected.projectionStorage, "Unexpected projection storage");
    }
    assert(actual.accumulation === "fp32", "Unexpected accumulation precision");
    assert(actual.headBits === bits, "Unexpected head precision");
}

export function validateFixture(fixture, settings, prompt) {
    assert(fixture.sourceSettings.bits === settings.bits, "Final suite head bits differ from historical reference");
    assert(fixture.sourceSettings.profile === settings.profile, "Final suite profile differs from historical reference");
    assert(fixture.sourceSettings.context === settings.context, "Final suite context differs from historical reference");
    assert(fixture.sourceSettings.forced === settings.forced, "Final suite decode length differs from historical reference");
    assert(sameIds(fixture.promptTokens, prompt), "Final suite prompt differs from historical reference");
    assert(fixture.expectedIds.length === settings.forced + 1, "Invalid historical reference token count");
}

// Two identical teacher-forced passes, with the same cached token sequence on
// every mode and no CPU full-vocabulary readback. Both passes are retained.
// The historical baseline is from the user's prior Mac run, not a fresh iOS
// FP32 oracle. A mismatch is recorded, not treated as an automatic crash.
export async function runFinalCompact(model, settings, entry, fixture, hooks) {
    const {checkStop, checkpoint, persist, inventory} = hooks;
    const prompt = fixture.promptTokens;
    const expected = fixture.expectedIds;
    const runs = [];
    entry.finalCompact = {referenceSource: fixture.source, runs};
    for (let pass = 0; pass < 2; pass++) {
        model.resetCache();
        const run = {pass: pass + 1, steps: []};
        runs.push(run);
        for (let step = 0; step <= settings.forced; step++) {
            checkStop();
            checkpoint(`${entry.mode}: compact pass ${pass + 1}/2 step ${step}/${settings.forced}`);
            const input = step === 0 ? prompt : [expected[step - 1]];
            const position = step === 0 ? 0 : prompt.length + step - 1;
            const start = performance.now();
            const result = await model.greedy(input, position, {compact: true});
            const elapsedMs = performance.now() - start;
            run.steps.push({
                step, elapsedMs, nextTokenId: result.nextTokenId,
                expectedId: expected[step], argmaxMatch: result.nextTokenId === expected[step],
                maxLogit: result.value, minLogit: result.min
            });
            persist();
        }
        const decodeMs = run.steps.slice(1).reduce((sum, step) => sum + step.elapsedMs, 0);
        run.prefillMs = run.steps[0].elapsedMs;
        run.tokensPerSecond = settings.forced * 1000 / decodeMs;
        run.argmaxMatches = run.steps.filter(step => step.argmaxMatch).length;
        run.cache = model.cacheSummary();
        run.inventory = inventory();
        persist();
    }
    entry.finalCompact.meanPrefillMs = runs.reduce((sum, run) => sum + run.prefillMs, 0) / runs.length;
    const decodeMs = runs.reduce((sum, run) => sum + run.steps.slice(1).reduce((s, step) => s + step.elapsedMs, 0), 0);
    entry.finalCompact.tokensPerSecond = settings.forced * runs.length * 1000 / decodeMs;
    entry.finalCompact.repeatMatches = sameIds(runs[0].steps.map(step => step.nextTokenId), runs[1].steps.map(step => step.nextTokenId));
    persist();
}

function checkedState(model, state, tokens, label) {
    const info = model.stateInfo(state);
    assert(info.valid && info.position === tokens.length && sameIds(info.tokenIds, tokens), `${label}: invalid state or token history`);
    const layers = info.layers.filter(Boolean);
    assert(layers.length === 15 && info.layers.slice(15).every(layer => layer === null), `${label}: unexpected physical KV layout`);
    for (const layer of layers) {
        assert(layer.length === tokens.length && layer.oldest <= layer.length && layer.length - layer.oldest <= layer.capacity, `${label}: invalid KV range`);
        assert(layer.sliding ? layer.oldest <= Math.max(0, layer.length - 512) : layer.oldest === 0, `${label}: required history overwritten`);
    }
    return {position: info.position, allocatedBytes: info.allocatedBytes, retainedBytes: info.retainedBytes, local: info.layers[13], global: info.layers[14]};
}

// Equal policy for every agent. Persistent prefix, temporary working clone,
// 24-token suffix, and 16 actual greedy decode calls, then release the clone.
// Retained prefixes grow by 24 tokens per round and cross the local ring edge.
export async function runFinalStress(model, settings, entry, hooks) {
    const {checkStop, checkpoint, persist, inventory, fixture} = hooks;
    const states = [];
    const retained = [];
    const suffixLength = 24;
    const decodeCount = 16;
    const rounds = [];
    let working = null;
    let snapshot = null;
    let failure = null;
    await model.activateState(model.defaultState);
    model.resetCache();
    const initial = model.stateSummary();
    const stress = entry.stress = {
        status: "running", states: settings.agents, suffixLength, decodeCount, rounds, initial,
        initialInventory: inventory(), peakObservedStateBytes: initial.allocatedBytes,
        completedCalls: 0, expectedCalls: settings.agents * settings.rounds, checks: []
    };
    function recordCheck(name, passed, details = {}) {
        stress.checks.push({name, passed, ...details});
        persist();
        assert(passed, `Stress validation: ${name}`);
    }
    function observe() {
        const state = model.stateSummary();
        stress.peakObservedStateBytes = Math.max(stress.peakObservedStateBytes, state.allocatedBytes);
        return state;
    }
    try {
        model.setCacheBudget(settings.budget ? settings.budget * 1048576 : Infinity);
        for (let i = 0; i < settings.agents; i++) {
            checkStop();
            checkpoint(`${entry.mode}: stress create agent ${i + 1}/${settings.agents}`);
            states.push(await model.createState());
            const prefix = fixture(settings.stressContext, i);
            prefix[1] = 1000 + i;
            retained.push(prefix);
            stress.afterCreate = observe();
            persist();
        }
        for (let round = 0; round < settings.rounds; round++) {
            const calls = [];
            rounds.push(calls);
            for (let i = 0; i < states.length; i++) {
                checkStop();
                const prefix = retained[i];
                const name = `${entry.mode}: round ${round + 1}/${settings.rounds}, agent ${i + 1}/${states.length}`;
                const suffix = fixture(suffixLength + 1, i + round).slice(1);
                const prompt = [...prefix, ...suffix];
                const call = {agent: i + 1, round: round + 1, prefixTokens: prefix.length, suffixTokens: suffix.length, decodeMs: [], decodedIds: []};
                calls.push(call);
                const totalStart = performance.now();
                const ioBefore = hooks.ioStats?.();
                checkpoint(`${name}: prepare prefix`);
                call.prepared = await model.preparePrefix(prefix, {state: states[i]});
                const expectedReuse = round === 0 ? 0 : prefix.length - suffixLength;
                assert(call.prepared.reused === expectedReuse && call.prepared.computed === prefix.length - expectedReuse, `${name}: unexpected prefix reuse`);
                call.source = checkedState(model, states[i], prefix, name);
                checkpoint(`${name}: clone`);
                const clone = await model.cloneState(states[i]);
                working = clone.state;
                call.cloneBytes = clone.copiedBytes;
                call.cloneMs = clone.elapsedMs;
                call.afterClone = observe();
                checkpoint(`${name}: cached prefill`);
                const result = await model.prefillWithCache(prompt, {state: working, compact: true});
                assert(result.cache.reused === prefix.length && result.cache.computed === suffix.length, `${name}: working prefix not reused`);
                call.cache = result.cache;
                call.firstTokenId = result.nextTokenId;
                let next = result.nextTokenId;
                const workingTokens = prompt.slice();
                for (let step = 0; step < decodeCount; step++) {
                    checkStop();
                    checkpoint(`${name}: decode ${step + 1}/${decodeCount}`, false);
                    const t = performance.now();
                    const decoded = await model.greedy([next], workingTokens.length, {compact: true});
                    call.decodeMs.push(performance.now() - t);
                    workingTokens.push(next);
                    call.decodedIds.push(next);
                    next = decoded.nextTokenId;
                    if ((step + 1) % 4 === 0 || step + 1 === decodeCount) persist();
                }
                call.nextTokenId = next;
                call.working = checkedState(model, working, workingTokens, name);
                checkedState(model, states[i], prefix, `${name}: source unchanged`);
                call.afterDecode = observe();
                call.tokensPerSecond = decodeCount * 1000 / call.decodeMs.reduce((sum, ms) => sum + ms, 0);
                call.wallElapsedMsBeforeReplay = performance.now() - totalStart;

                // One replay each after crossing the ring boundary. The retained
                // source stays untouched; a snapshot is temporary and released.
                if (round === settings.rounds - 1 && i === 0) {
                    checkpoint(`${name}: snapshot / restore / replay`);
                    const saved = await model.saveCache(states[i]);
                    snapshot = saved.snapshot;
                    call.snapshotPeak = observe();
                    await model.restoreCache(snapshot, {state: working});
                    checkedState(model, working, prefix, `${name}: restored snapshot`);
                    await model.releaseCache(snapshot);
                    snapshot = null;
                    const replay = await model.prefillWithCache(prompt, {state: working, compact: true});
                    recordCheck("snapshot replay argmax", replay.nextTokenId === call.firstTokenId, {expected: call.firstTokenId, actual: replay.nextTokenId});
                }
                if (round === settings.rounds - 1 && i === states.length - 1) {
                    checkpoint(`${name}: rewind / replay`);
                    assert(model.canRewindCache(prefix.length), `${name}: unable to rewind retained window`);
                    await model.rewindCache(prefix.length);
                    checkedState(model, working, prefix, `${name}: rewound clone`);
                    const replay = await model.prefillWithCache(prompt, {state: working, compact: true});
                    recordCheck("rewind replay argmax", replay.nextTokenId === call.firstTokenId, {expected: call.firstTokenId, actual: replay.nextTokenId});
                }
                checkpoint(`${name}: release clone`);
                await model.activateState(model.defaultState);
                await model.releaseState(working);
                working = null;
                call.afterRelease = observe();
                assert(call.afterRelease.states === states.length + 1 && call.afterRelease.snapshots === 0, `${name}: leaked state handle`);
                const workingBytes = call.afterDecode.entries.find(item => item.id === call.afterDecode.active)?.allocatedBytes;
                assert(workingBytes !== undefined && call.afterRelease.allocatedBytes === call.afterDecode.allocatedBytes - workingBytes, `${name}: clone allocation not released`);
                for (let j = 0; j < states.length; j++) {
                    if (j === i) checkedState(model, states[j], prefix, `${name}: retained source`);
                    // Agents not yet prepared in the first round have no valid populated history.
                    else if (round > 0 || j < i) {
                        const expected = retained[j].slice(0, retained[j].length - suffixLength);
                        // Agents after i in round > 0 still hold the preceding round's prefix.
                        checkedState(model, states[j], expected, `${name}: isolated agent ${j + 1}`);
                    }
                }
                call.inventory = inventory();
                call.scratch = model.ops.scratch.summary();
                if (ioBefore) {
                    const after = hooks.ioStats();
                    call.parameterIO = Object.fromEntries(["requests", "attempts", "retries", "failures", "deduplicatedRows"].map(key => [key, after[key] - ioBefore[key]]));
                }
                assert(call.scratch.live === 0, `${name}: scratch buffer leak`);
                retained[i] = prompt;
                stress.completedCalls++;
                persist();
            }
        }
        recordCheck("all scheduled calls complete", stress.completedCalls === stress.expectedCalls);
        stress.status = "pass";
    } catch (error) {
        failure = error;
        stress.status = error.name === "CacheBudgetError" ? "budget-exceeded" : "fail";
        stress.error = String(error.stack ?? error);
        stress.failedAt = hooks.failureContext?.();
        persist();
    } finally {
        try {
            checkpoint(`${entry.mode}: stress cleanup`);
            await model.activateState(model.defaultState);
            if (snapshot) await model.releaseCache(snapshot);
            if (working) await model.releaseState(working);
            for (const state of states) await model.releaseState(state);
            model.setCacheBudget(Infinity);
            stress.final = model.stateSummary();
            stress.finalInventory = inventory();
            recordCheck("all extra states released", stress.final.states === initial.states && stress.final.snapshots === initial.snapshots && stress.final.allocatedBytes === initial.allocatedBytes);
            recordCheck("no live scratch buffers", model.ops.scratch.summary().live === 0);
        } catch (error) {
            stress.cleanupError = String(error.stack ?? error);
            failure ??= error;
            stress.status = "fail";
        }
        persist();
    }
    if (failure) throw failure;
}
