import { parameterIOStats } from "../parameter-io.js";

// Test only. Exercise the exact PLE ownership race on the real selected GPU.
// One synthetic transport failure is recovered by the production retry layer;
// an independent terminal embedding failure must not orphan the PLE output.
export async function runReliabilityProbe(model, ids, inventory, {network = true} = {}) {
    const before = inventory();
    const ioBefore = parameterIOStats();
    const originalFetch = globalThis.fetch;
    const originalEmbedding = model.headReader.embeddingRows;
    const originalPle = model.reader.pleRowsToGpu;
    const originalGather = model.embeddingGatherPipeline;
    const injectedError = new Error("Injected terminal embedding failure (test only)");
    let injectedRange = null;
    let pleBuffer = null;
    let caught = null;
    try {
        if (network) {
            globalThis.fetch = function(url, options) {
                const range = new Headers(options?.headers).get("Range");
                if (range && !injectedRange) {
                    injectedRange = {url: String(url), range};
                    return Promise.reject(new TypeError("Injected transient Range fetch failure (test only)"));
                }
                return originalFetch.call(globalThis, url, options);
            };
        }
        // Deliberately exercise the old CPU read path. The production Gather
        // branch no longer calls embeddingRows; its ownership is tested separately.
        model.embeddingGatherPipeline = null;
        model.headReader.embeddingRows = async () => { throw injectedError; };
        model.reader.pleRowsToGpu = async function(...args) {
            const buffer = await originalPle.apply(this, args);
            pleBuffer = {label: buffer.label, size: buffer.size};
            return buffer;
        };
        try {
            const result = await model.inputBuffers(ids);
            result.embed.destroy();
            result.ple.destroy();
        } catch (error) {
            caught = error;
        }
        await model.device.queue.onSubmittedWorkDone();
    } finally {
        globalThis.fetch = originalFetch;
        model.headReader.embeddingRows = originalEmbedding;
        if (originalGather !== undefined) model.embeddingGatherPipeline = originalGather;
        model.reader.pleRowsToGpu = originalPle;
    }
    const after = inventory();
    const ioAfter = parameterIOStats();
    const verifiedInventory = before.supported && after.supported && !before.incomplete && !after.incomplete;
    const expectedPleBytes = ids.length * 35 * 256 * model.ops.activationBytes;
    const result = {
        status: "pass", before, after, ioBefore, ioAfter, injectedRange, pleBuffer, expectedPleBytes,
        caughtExpectedFailure: caught === injectedError,
        caughtError: String(caught),
        retryObserved: network ? !!injectedRange && ioAfter.retries > ioBefore.retries : null,
        pleCreated: pleBuffer?.size === expectedPleBytes,
        bufferDelta: after.bytes - before.bytes,
        inventoryVerified: verifiedInventory,
        pendingReads: ioAfter.pendingCount,
    };
    if (!result.caughtExpectedFailure || !result.pleCreated || result.retryObserved === false ||
        (verifiedInventory && result.bufferDelta !== 0) || result.pendingReads !== 0) {
        result.status = "fail";
    }
    if (!verifiedInventory && result.status === "pass") result.status = "unverified-inventory";
    return result;
}
