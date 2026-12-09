// Bounded, transport-only retries. No persistent parameter-row cache.
const RETRY_HTTP = new Set([408, 425, 429, 500, 502, 503, 504]);
const counters = {requests: 0, attempts: 0, retries: 0, failures: 0, deduplicatedRows: 0};
const pending = new Map();
const recent = [];
let sequence = 0;

export class RetryableReadError extends Error {}

export function parameterIOStats() {
    return {...counters, pendingCount: pending.size, pending: Array.from(pending.values()).slice(0, 16), recentFailures: recent.slice()};
}

function note(event) {
    recent.push(event);
    if (recent.length > 24) recent.shift();
}

export async function fetchParameter(url, options, consume, {
    attempts = 3,
    timeoutMs = 60_000,
    backoffMs = 250,
} = {}) {
    const address = String(url);
    const range = new Headers(options?.headers).get("Range");
    const description = `${address}${range ? ` [${range}]` : ""}`;
    counters.requests++;
    for (let attempt = 1; attempt <= attempts; attempt++) {
        const id = ++sequence;
        const controller = new AbortController();
        const started = performance.now();
        const timer = setTimeout(() => controller.abort(), timeoutMs);
        let response;
        let retry = false;
        let failed = false;
        counters.attempts++;
        pending.set(id, {url: address, range, attempt, started: new Date().toISOString()});
        try {
            response = await fetch(url, {...options, signal: controller.signal});
            if (RETRY_HTTP.has(response.status)) {
                throw new RetryableReadError(`HTTP ${response.status}`);
            }
            return await consume(response);
        } catch (error) {
            failed = true;
            const transient = error instanceof RetryableReadError || error instanceof TypeError || controller.signal.aborted || error?.name === "NetworkError" || error?.name === "AbortError";
            retry = transient && attempt < attempts;
            note({url: address, range, attempt, retry, elapsedMs: performance.now() - started, error: String(error), status: response?.status ?? null});
            if (!retry) {
                counters.failures++;
                throw new Error(`Parameter read failed: ${description}; attempt ${attempt}/${attempts}; ${error?.message ?? error}`, {cause: error});
            }
            counters.retries++;
        } finally {
            clearTimeout(timer);
            pending.delete(id);
            // Abort releases a failed/abandoned response without waiting for a body drain.
            if (failed || (response && !response.bodyUsed)) controller.abort();
        }
        if (retry) await new Promise(resolve => setTimeout(resolve, backoffMs * 2 ** (attempt - 1)));
    }
}

