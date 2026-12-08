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

export async function settleReads(promises) {
    const results = await Promise.allSettled(promises);
    const failed = results.find(result => result.status === "rejected");
    if (failed) throw failed.reason;
    return results.map(result => result.value);
}

// Bound row fan-out so a permanent outage does not schedule every remaining
// row and its retries. Already-started pairs still settle before returning.
export async function readRowsBounded(requests, read, concurrency = 4) {
    let cursor = 0;
    let failed = false;
    const worker = async () => {
        while (!failed && cursor < requests.length) {
            const request = requests[cursor++];
            try {
                await read(request);
            } catch (error) {
                failed = true;
                throw error;
            }
        }
    };
    await settleReads(Array.from({length: Math.min(concurrency, requests.length)}, worker));
}

export function groupRows(ids) {
    const groups = new Map();
    for (let i = 0; i < ids.length; i++) {
        const id = Number(ids[i]);
        let rows = groups.get(id);
        if (!rows) {
            rows = [];
            groups.set(id, rows);
        } else {
            counters.deduplicatedRows++;
        }
        rows.push(i);
    }
    return groups;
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

// CPU file-data cache for the older Remote BF16 transport only. It never
// caches GPU buffers or agent states. The persistent browser cache is separate.
export class BoundedReadCache {
    constructor(maxBytes = 64 * 1024 * 1024) {
        if (!Number.isSafeInteger(maxBytes) || maxBytes < 0) throw new Error("Invalid read cache budget");
        this.maxBytes = maxBytes;
        this.bytes = 0;
        this.entries = new Map();
        this.pending = new Map();
    }

    async read(key, load) {
        if (this.entries.has(key)) {
            const buffer = this.entries.get(key);
            this.entries.delete(key);
            this.entries.set(key, buffer);
            return buffer;
        }
        if (this.pending.has(key)) return this.pending.get(key);
        const promise = Promise.resolve().then(load).then(buffer => {
            if (!(buffer instanceof ArrayBuffer)) throw new Error("Expected file ArrayBuffer");
            if (buffer.byteLength <= this.maxBytes && this.maxBytes > 0) {
                while (this.bytes + buffer.byteLength > this.maxBytes && this.entries.size) {
                    const oldest = this.entries.keys().next().value;
                    this.bytes -= this.entries.get(oldest).byteLength;
                    this.entries.delete(oldest);
                }
                this.entries.set(key, buffer);
                this.bytes += buffer.byteLength;
            }
            return buffer;
        });
        this.pending.set(key, promise);
        try {
            return await promise;
        } finally {
            this.pending.delete(key);
        }
    }
}

export const TURBO_BUILD = "turbo-1.0.0";
