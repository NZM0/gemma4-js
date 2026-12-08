// State ownership is separate from the model weights and shared compute runtime.
// Handles are model-local, opaque and invalid after release/dispose.
export class CacheBudgetError extends Error {
    constructor(required, budget) {
        super(`KV cache budget exceeded: ${required} > ${budget} bytes`);
        this.name = "CacheBudgetError";
        this.requiredBytes = required;
        this.budgetBytes = budget;
    }
}

export function commonPrefixLength(a, b) {
    let i = 0;
    const end = Math.min(a.length, b.length);
    while (i < end && a[i] === b[i]) i++;
    return i;
}

export function cacheBytes(caches) {
    return caches.reduce((sum, cache) => sum + (cache ? cache.capacity * (cache.rowBytes ?? cache.headDim * 4) * 2 : 0), 0);
}

function newRecord(caches = []) {
    return {caches, shared: {}, tokens: [], signature: null, valid: true};
}

function restoreShared(record) {
    record.shared = record.tokens.length ? {sliding: record.caches[13], full: record.caches[14]} : {};
}

function disposeCaches(caches) {
    for (const cache of caches) cache?.dispose();
}

export class InferenceStates {
    constructor(model, makeCache) {
        this.model = model;
        this.makeCache = makeCache;
        this.states = new Map();
        this.snapshots = new Map();
        this.nextId = 1;
        this.defaultHandle = this.insert(this.states, "state", newRecord());
        this.activeHandle = this.defaultHandle;
        this.budget = Infinity;
    }

    insert(map, kind, record) {
        const handle = Object.freeze({kind, id: this.nextId++});
        map.set(handle, record);
        return handle;
    }

    get active() {
        return this.get(this.states, this.activeHandle);
    }

    get(map, handle) {
        const record = map.get(handle);
        if (!record) throw new Error("Unknown, foreign or released cache handle");
        return record;
    }

    isValid(record) {
        const position = record.tokens.length;
        if (!record.valid || record.caches.length !== 35) return false;
        for (let i = 0; i < record.caches.length; i++) {
            const cache = record.caches[i];
            if (i >= 15) {
                if (cache !== null) return false;
                continue;
            }
            if (!cache || cache.length !== position || cache.oldest < 0 || cache.oldest > position ||
                position - cache.oldest > cache.capacity || !cache.canRewind(position)) return false;
        }
        return position > 0
            ? record.shared.sliding === record.caches[13] && record.shared.full === record.caches[14]
            : Object.keys(record.shared).length === 0;
    }

    assertValid(record) {
        if (!this.isValid(record)) throw new Error("Invalid inference state; reset or restore required");
    }

    bytes() {
        let bytes = 0;
        for (const map of [this.states, this.snapshots]) {
            for (const record of map.values()) bytes += cacheBytes(record.caches);
        }
        return bytes;
    }

    ensureBudget(extraBytes) {
        const required = this.bytes() + extraBytes;
        if (required > this.budget) throw new CacheBudgetError(required, this.budget);
    }

    setBudget(bytes) {
        if (bytes !== Infinity && (!Number.isSafeInteger(bytes) || bytes < 0)) throw new Error("Invalid cache budget");
        const required = this.bytes();
        if (required > bytes) throw new CacheBudgetError(required, bytes);
        this.budget = bytes;
    }

    ensureGrowth(end) {
        if (this.budget === Infinity) return;
        let extra = 0;
        for (const cache of this.active.caches) {
            if (cache && !cache.sliding && end > cache.capacity) {
                // Conservative peak: count new allocations before retiring old buffers.
                extra += Math.min(cache.maxSeq, Math.max(cache.capacity * 2, end)) * (cache.rowBytes ?? cache.headDim * 4) * 2;
            }
        }
        this.ensureBudget(extra);
    }

    // WebGPU allocation/validation errors are asynchronous, not necessarily JS throws.
    // Scope only the extra state allocations/copies, never the hot forward path.
    async checkedAllocation(allocate, cleanup) {
        const device = this.model.device;
        let result;
        let failure;
        let scopes = 0;
        try {
            device.pushErrorScope("out-of-memory");
            scopes++;
            device.pushErrorScope("validation");
            scopes++;
            result = allocate();
            await device.queue.onSubmittedWorkDone();
            if (this.model._deviceLost) throw new Error("GPU device lost during cache allocation/copy");
        } catch (error) {
            failure = error;
        } finally {
            while (scopes > 0) {
                scopes--;
                try {
                    const error = await device.popErrorScope();
                    if (error && !failure) failure = new Error(`KV cache allocation/copy: ${error.message}`);
                } catch (error) {
                    if (!failure) failure = error;
                }
            }
        }
        if (failure) {
            cleanup();
            throw failure;
        }
        return result;
    }

    async create() {
        const model = this.model;
        const template = this.get(this.states, this.defaultHandle).caches;
        const extra = template.reduce((sum, c) => sum + (c ? c.initialCapacity * (c.rowBytes ?? c.headDim * 4) * 2 : 0), 0);
        this.ensureBudget(extra);
        const caches = [];
        await this.checkedAllocation(() => {
            for (const layer of model.layers) caches.push(layer.s.shared ? null : this.makeCache(layer));
        }, () => disposeCaches(caches));
        return this.insert(this.states, "state", newRecord(caches));
    }

    async activate(handle) {
        this.get(this.states, handle);
        if (handle === this.activeHandle) return;
        await this.model.device.queue.onSubmittedWorkDone();
        this.activeHandle = handle;
        // Bind groups are keyed by buffer identity, so switching does not require clearing.
    }

    async copyRecord(source) {
        this.assertValid(source);
        this.ensureBudget(cacheBytes(source.caches));
        const caches = [];
        let copiedBytes = 0;
        const device = this.model.device;
        await this.checkedAllocation(() => {
            const encoder = device.createCommandEncoder({label: "kv-state-copy"});
            for (const cache of source.caches) {
                if (!cache) {
                    caches.push(null);
                    continue;
                }
                const copy = cache.emptyClone();
                caches.push(copy);
                copiedBytes += cache.copyTo(encoder, copy);
            }
            device.queue.submit([encoder.finish()]);
        }, () => disposeCaches(caches));
        const record = {...newRecord(caches), tokens: source.tokens.slice(), signature: source.signature};
        restoreShared(record);
        return {record, copiedBytes};
    }

    async clone(handle) {
        const start = performance.now();
        const {record, copiedBytes} = await this.copyRecord(this.get(this.states, handle));
        const state = this.insert(this.states, "state", record);
        return {state, copiedBytes, elapsedMs: performance.now() - start};
    }

    async save(handle) {
        const start = performance.now();
        const {record, copiedBytes} = await this.copyRecord(this.get(this.states, handle));
        const snapshot = this.insert(this.snapshots, "snapshot", record);
        return {snapshot, copiedBytes, elapsedMs: performance.now() - start};
    }

    async restore(snapshot, state) {
        const start = performance.now();
        const target = this.get(this.states, state);
        const {record, copiedBytes} = await this.copyRecord(this.get(this.snapshots, snapshot));
        // Commit only after allocation, GPU copy and validation have completed.
        this.states.set(state, record);
        this.model.ops.bindings.clear();
        disposeCaches(target.caches);
        return {state, copiedBytes, elapsedMs: performance.now() - start};
    }

    reset() {
        const record = this.active;
        for (const cache of record.caches) cache?.reset();
        record.tokens = [];
        record.shared = {};
        record.signature = null;
        record.valid = true;
    }

    canRewind(position, record = this.active) {
        if (!this.isValid(record) || !Number.isInteger(position) || position < 0 || position > record.tokens.length) return false;
        return record.caches.every(cache => !cache || cache.canRewind(position));
    }

    rewind(position) {
        if (!this.canRewind(position)) throw new Error("Cannot rewind: required KV has been overwritten or state is invalid");
        if (position === 0) {
            this.reset();
            return;
        }
        const record = this.active;
        for (const cache of record.caches) cache?.rewind(position);
        record.tokens.length = position;
        restoreShared(record);
    }

    info(handle) {
        const map = handle?.kind === "snapshot" ? this.snapshots : this.states;
        const record = this.get(map, handle);
        return {
            kind: handle.kind,
            id: handle.id,
            active: handle === this.activeHandle,
            valid: this.isValid(record),
            position: record.tokens.length,
            tokenIds: record.tokens.slice(),
            signature: record.signature,
            allocatedBytes: cacheBytes(record.caches),
            retainedBytes: record.caches.reduce((sum, cache) => sum + (cache ? (cache.length - cache.oldest) * (cache.rowBytes ?? cache.headDim * 4) * 2 : 0), 0),
            layers: record.caches.map(cache => cache ? {length: cache.length, capacity: cache.capacity, oldest: cache.oldest, sliding: cache.sliding, dtype: cache.dtype ?? "fp32", rowBytes: cache.rowBytes ?? cache.headDim * 4} : null)
        };
    }

    async release(handle) {
        const map = handle?.kind === "snapshot" ? this.snapshots : this.states;
        const record = this.get(map, handle);
        if (handle === this.activeHandle || handle === this.defaultHandle) throw new Error("Cannot release active/default state; switch first");
        const start = performance.now();
        const bytes = cacheBytes(record.caches);
        await this.model.device.queue.onSubmittedWorkDone();
        this.model.ops.bindings.clear();
        disposeCaches(record.caches);
        map.delete(handle);
        return {releasedBytes: bytes, elapsedMs: performance.now() - start};
    }

    summary() {
        return {
            states: this.states.size,
            snapshots: this.snapshots.size,
            allocatedBytes: this.bytes(),
            budgetBytes: Number.isFinite(this.budget) ? this.budget : null,
            active: this.activeHandle.id,
            entries: [...this.states.keys(), ...this.snapshots.keys()].map(handle => {
                const {id, kind, active, valid, position, allocatedBytes} = this.info(handle);
                return {id, kind, active, valid, position, allocatedBytes};
            })
        };
    }

    dispose() {
        for (const map of [this.states, this.snapshots]) {
            for (const record of map.values()) disposeCaches(record.caches);
            map.clear();
        }
    }
}

export const TURBO_BUILD = "turbo-1.0.0";
