import { fetchParameter, RetryableReadError } from "./parameter-io.js";
import { CorePlusW4PleShardReader } from "./gpu-runtime.js";
import { TurboHeadReader } from "./head-reader.js";

const BLOCK = 4 * 1024 * 1024;
let active = 0;
const waiting = [];

async function limited(fn) {
    if (active >= 4) {
        await new Promise(resolve => waiting.push(resolve));
    } else {
        active++;
    }
    try {
        return await fn();
    } finally {
        const next = waiting.shift();
        if (next) next();
        else active--;
    }
}

export class RangeFile {
    constructor(url, size = undefined, name = undefined) {
        this.url = String(url);
        this.size = size;
        this.name = name ?? this.url.split("/").pop();
    }

    slice(start, end) {
        return { arrayBuffer: () => this.read(start, end) };
    }

    async read(start, end) {
        if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || (this.size !== undefined && end > this.size)) {
            throw new Error(`Invalid file range: ${this.url} ${start}:${end}`);
        }
        if (start === end) return new ArrayBuffer(0);
        if (end - start <= BLOCK) return this.block(start, end);
        const out = new Uint8Array(end - start);
        for (let offset = start; offset < end; offset += BLOCK) {
            out.set(new Uint8Array(await this.block(offset, Math.min(end, offset + BLOCK))), offset - start);
        }
        return out.buffer;
    }

    async block(start, end) {
        return limited(() => fetchParameter(this.url, {
            headers: { Range: `bytes=${start}-${end - 1}` },
            cache: "no-store",
        }, async response => {
            const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(response.headers.get("Content-Range") ?? "");
            if (response.status !== 206 || !range || Number(range[1]) !== start || Number(range[2]) !== end - 1 || Number(range[3]) < end || (this.size !== undefined && Number(range[3]) !== this.size)) {
                throw new Error(`Range response invalid (${response.status}). Server must support HTTP 206 and expose Content-Range.`);
            }
            const buffer = await response.arrayBuffer();
            if (buffer.byteLength !== end - start) throw new RetryableReadError("Truncated range");
            return buffer;
        }));
    }
}

async function manifestAt(url) {
    return fetchParameter(url, {cache: "no-store"}, async response => {
        if (!response.ok) throw new Error(`Manifest HTTP ${response.status}: ${url}`);
        return response.json();
    });
}

export async function loadBundled(bits, base = new URL("../", import.meta.url)) {
    const pleBase = new URL("webgpu-distribution/ple-w4/", base);
    const ple = await manifestAt(new URL("manifest.json", pleBase));
    const shardFiles = ple.shards.map(shard => new RangeFile(new URL(shard.file, pleBase), undefined, shard.file));
    const manifestFile = { text: async () => JSON.stringify(ple) };
    let headReader = null;
    let coreFile;
    if (bits === 0) {
        coreFile = new RangeFile(new URL("webgpu-distribution/core.safetensors", base));
    } else {
        const turboBase = new URL("turbo-distribution/", base);
        const manifest = await manifestAt(new URL("manifest.json", turboBase));
        const mode = manifest.modes?.[String(bits)];
        if (!mode) throw new Error(`Missing INT${bits} distribution`);
        const files = new Map();
        for (const chunk of mode.chunks) {
            for (const key of ["packed", "scales"]) {
                files.set(chunk[key], new RangeFile(new URL(chunk[key], turboBase), chunk[key + "_bytes"]));
            }
        }
        headReader = new TurboHeadReader(manifest, files, bits);
        coreFile = new RangeFile(new URL(manifest.core, turboBase));
    }
    const reader = await CorePlusW4PleShardReader.fromFiles(coreFile, manifestFile, shardFiles);
    return { reader, headReader };
}

export const TURBO_BUILD = "turbo-1.0.0";
