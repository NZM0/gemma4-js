
// Step 10.19: GPU-resident Gemma 4 E2B-it QAT W4A16 runtime.
// Heavy model math stays in WebGPU buffers. CPU is used only for
// safetensors byte-range I/O, tiny embedding-row decode, and final Top-K readback.

const U = GPUBufferUsage;

function align4(n) { return Math.max(4, (n + 3) & ~3); }

export function createBuffer(device, size, usage, label="") {
    return device.createBuffer({size: align4(size), usage, label});
}

export function uploadBytes(device, bytes, usage=U.STORAGE, label="") {
    const b=createBuffer(device, bytes.byteLength, usage|U.COPY_DST, label);
    device.queue.writeBuffer(b,0,bytes.buffer,bytes.byteOffset,bytes.byteLength);
    return b;
}

export function uploadF32(device, data, usage=U.STORAGE, label="") {
    return uploadBytes(device,new Uint8Array(data.buffer,data.byteOffset,data.byteLength),usage,label);
}

export function uploadU32(device, data, usage=U.UNIFORM, label="") {
    return uploadBytes(device,new Uint8Array(data.buffer,data.byteOffset,data.byteLength),usage,label);
}

export async function readF32(device, buffer, count) {
    const bytes=count*4;
    const rb=createBuffer(device,bytes,U.COPY_DST|U.MAP_READ,"readback");
    const enc=device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer,0,rb,0,bytes);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out=new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return out;
}

export class SafeFileReader {
    constructor(file) {
        this.file=file;
        this.header=null;
        this.metadata={};
        this.dataStart=null;
    }
    async init() {
        const a=await this.file.slice(0,8).arrayBuffer();
        const headerLength=Number(new DataView(a).getBigUint64(0,true));
        const headerBytes=await this.file.slice(8,8+headerLength).arrayBuffer();
        this.header=JSON.parse(new TextDecoder("utf-8").decode(headerBytes));
        this.metadata=this.header.__metadata__??{};
        this.dataStart=8+headerLength;
        return this;
    }
    info(name) {
        const x=this.header[name];
        if(!x) throw new Error(`Tensor not found: ${name}`);
        return x;
    }
    async bytes(name) {
        const x=this.info(name), [s,e]=x.data_offsets;
        return this.file.slice(this.dataStart+s,this.dataStart+e).arrayBuffer();
    }
    async rangeInTensor(name, byteOffset, byteLength) {
        const x=this.info(name), [s,e]=x.data_offsets;
        if(byteOffset<0 || byteOffset+byteLength>e-s) throw new Error(`Range outside ${name}`);
        return this.file.slice(this.dataStart+s+byteOffset,this.dataStart+s+byteOffset+byteLength).arrayBuffer();
    }
    async bf16(name) {
        return bf16ToF32(await this.bytes(name));
    }
    async scalarBF16(name) {
        return (await this.bf16(name))[0];
    }
    async bf16Rows(name, ids) {
        const x=this.info(name);
        if(x.dtype!=="BF16" || x.shape.length!==2) throw new Error(`${name}: BF16 rank2 expected`);
        const width=x.shape[1], rowBytes=width*2;
        const out=new Float32Array(ids.length*width);
        for(let j=0;j<ids.length;j++) {
            const buf=await this.rangeInTensor(name,ids[j]*rowBytes,rowBytes);
            out.set(bf16ToF32(buf),j*width);
        }
        return out;
    }
}


/**
 * Temporary validation reader for the WebGPU distribution split.
 *
 * CORE tensors come from core.safetensors.
 * The original checkpoint is consulted ONLY for the PLE tensor.
 *
 * This class deliberately presents the same reader interface as
 * SafeFileReader so Gemma4WebGPU itself does not need to know that
 * the model is split across two files.
 */
export class CorePlusOriginalPleReader {
    constructor(coreReader, originalReader) {
        this.coreReader = coreReader;
        this.originalReader = originalReader;
        this.pleName = "model.language_model.embed_tokens_per_layer.weight";

        this.header = {
            ...coreReader.header,
            [this.pleName]: originalReader.info(this.pleName),
        };

        this.metadata = coreReader.metadata;
    }

    static async fromFiles(coreFile, originalFile) {
        const [coreReader, originalReader] = await Promise.all([new SafeFileReader(coreFile).init(), new SafeFileReader(originalFile).init()]);
        const pleName = "model.language_model.embed_tokens_per_layer.weight";

        if (!originalReader.header[pleName]) {
            throw new Error("Original checkpoint does not contain the PLE tensor.");
        }

        if (coreReader.header[pleName]) {
            throw new Error("core.safetensors unexpectedly contains the PLE tensor.");
        }

        const role = coreReader.metadata["gemma4_webgpu_role"];

        if (role != null && role !== "core") {
            throw new Error(
                `Selected CORE file has unexpected role: ${role}`
            );
        }

        return new CorePlusOriginalPleReader(coreReader, originalReader);
    }

    _readerFor(name) {
        return (name === this.pleName) ? this.originalReader : this.coreReader;
    }

    info(name) {
        return this
            ._readerFor(name)
            .info(name);
    }

    async bytes(name) {
        return this
            ._readerFor(name)
            .bytes(name);
    }

    async rangeInTensor(name, byteOffset, byteLength) {
        return this
            ._readerFor(name)
            .rangeInTensor(name, byteOffset, byteLength);
    }

    async bf16(name) {
        return this
            ._readerFor(name)
            .bf16(name);
    }

    async scalarBF16(name) {
        return this
            ._readerFor(name)
            .scalarBF16(name);
    }

    async bf16Rows(name, ids) {
        return this
            ._readerFor(name)
            .bf16Rows(name, ids);
    }

    sourceFor(name) {
        return (name === this.pleName) ? "original checkpoint (PLE only)" : "core.safetensors";
    }
}


/**
 * Small validation-only W4 PLE bundle.
 *
 * This is intentionally separate from SafeFileReader and from the final
 * remote/sharded distribution design. It proves that the real Gemma runtime
 * can consume quantized PLE rows without consulting the original checkpoint.
 */
export class W4PleValidationBundle {
    constructor(manifest, packedFile, scalesFile) {
        this.manifest = manifest;
        this.packedFile = packedFile;
        this.scalesFile = scalesFile;
        this.rowIndex = new Map(manifest.token_ids.map((id, i) => [Number(id), i]));
        this.width = Number(manifest.width);
        this.groupSize = Number(manifest.group_size);
        this.packedRowBytes = Number(manifest.packed_row_bytes);
        this.scaleRowBytes = Number(manifest.scale_row_bytes);
        this.pipelineByDevice = new WeakMap();
    }

    static async fromFiles(manifestFile, packedFile, scalesFile) {
        const manifest = JSON.parse(await manifestFile.text());
        if (manifest.format !== "gemma4-ple-w4-runtime-validation-v0.1") {
            throw new Error(`Unexpected PLE W4 manifest: ${manifest.format}`);
        }
        if (manifest.width !== 8960 || manifest.group_size !== 32) {
            throw new Error("PLE W4 validation bundle has unexpected geometry.");
        }
        return new W4PleValidationBundle(manifest, packedFile, scalesFile);
    }

    _pipeline(device) {
        let pipeline = this.pipelineByDevice.get(device);
        if (pipeline) return pipeline;

        const module = device.createShaderModule({code: /* wgsl */`
struct P {
  rows:u32,
  width:u32,
  group_size:u32,
  groups_per_row:u32,
};
@group(0) @binding(0) var<storage,read> packed:array<u32>;
@group(0) @binding(1) var<storage,read> scales:array<u32>;
@group(0) @binding(2) var<storage,read_write> out:array<f32>;
@group(0) @binding(3) var<uniform> p:P;

fn byte_at(i:u32)->u32 {
  let w=packed[i>>2u];
  return (w>>((i&3u)*8u))&0xffu;
}
fn signed4(n:u32)->i32 {
  return select(i32(n),i32(n)-16,n>=8u);
}
fn scale_at(i:u32)->f32 {
  let w=scales[i>>1u];
  let sh=(i&1u)*16u;
  return bitcast<f32>(((w>>sh)&0xffffu)<<16u);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
  let i=gid.x;
  let total=p.rows*p.width;
  if(i>=total){return;}
  let row=i/p.width;
  let col=i-row*p.width;
  let packed_row_bytes=p.width/2u;
  let byte_index=row*packed_row_bytes+(col>>1u);
  let b=byte_at(byte_index);
  let nib=select(b&0xfu,(b>>4u)&0xfu,(col&1u)==1u);
  let group=row*p.groups_per_row+col/p.group_size;
  out[i]=f32(signed4(nib))*scale_at(group);
}
`});
        pipeline = device.createComputePipeline({
            layout:"auto",
            compute:{module,entryPoint:"main"},
        });
        this.pipelineByDevice.set(device,pipeline);
        return pipeline;
    }

    _dequantRowsToGpu(device, rowCount, packedBytes, scaleBytes) {
        const packedGpu = uploadBytes(device, packedBytes, U.STORAGE, "ple-shard-w4-packed");
        const scalesGpu = uploadBytes(device, scaleBytes, U.STORAGE, "ple-shard-w4-scales");

        const out = createBuffer(
            device,
            rowCount * this.width * 4,
            U.STORAGE | U.COPY_SRC,
            "token-ple-w4-dequant"
        );

        const params = uploadU32(
            device,
            new Uint32Array([rowCount, this.width, this.groupSize, this.width / this.groupSize]),
            U.UNIFORM,
            "ple-shard-w4-params"
        );

        const pipeline = this._pipeline(device);

        const bg = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                {
                    binding: 0,
                    resource: {
                        buffer: packedGpu,
                    },
                },
                {
                    binding: 1,
                    resource: {
                        buffer: scalesGpu,
                    },
                },
                {
                    binding: 2,
                    resource: {
                        buffer: out,
                    },
                },
                {
                    binding: 3,
                    resource: {
                        buffer: params,
                    },
                },
            ],
        });

        const enc = profileEncoder(device, "PLE row dequant");
        dispatchGrid(enc, pipeline, bg, Math.ceil(rowCount * this.width / 256), 1, "ple-row-dequant");
        submitProfileEncoder(device, enc);

        // Submission order guarantees the following Gemma dispatches see the
        // dequantized buffer before these temporary upload buffers disappear.
        packedGpu.destroy();
        scalesGpu.destroy();
        params.destroy();

        return out;
    }


    async rowsToGpu(device, ids) {
        const indices = ids.map(id => {
            const x = this.rowIndex.get(Number(id));
            if (x == null) {
                throw new Error(
                    `PLE W4 validation bundle does not contain token ${id}. ` + `The generated trajectory diverged from the reference, or the bundle needs another row.`
                );
            }
            return x;
        });

        // v0.1 deliberately gathers only requested rows from the small local
        // validation bundle. Final distribution will replace this with shards.
        const packedBytes = new Uint8Array(ids.length*this.packedRowBytes);
        const scaleBytes = new Uint8Array(ids.length*this.scaleRowBytes);

        await Promise.all(indices.map(async (srcIndex,j) => {
            const ps=srcIndex*this.packedRowBytes;
            const ss=srcIndex*this.scaleRowBytes;
            const [pbuf,sbuf]=await Promise.all([
                this.packedFile.slice(ps,ps+this.packedRowBytes).arrayBuffer(),
                this.scalesFile.slice(ss,ss+this.scaleRowBytes).arrayBuffer(),
            ]);
            packedBytes.set(new Uint8Array(pbuf),j*this.packedRowBytes);
            scaleBytes.set(new Uint8Array(sbuf),j*this.scaleRowBytes);
        }));

        const packedGpu=uploadBytes(device,packedBytes,U.STORAGE,"ple-w4-packed");
        const scalesGpu=uploadBytes(device,scaleBytes,U.STORAGE,"ple-w4-scales");
        const out=createBuffer(device, ids.length*this.width*4, U.STORAGE|U.COPY_SRC, "token-ple-w4-dequant");
        const params=uploadU32(
            device,
            new Uint32Array([ids.length, this.width, this.groupSize, this.width/this.groupSize]),
            U.UNIFORM,
            "ple-w4-params"
        );

        const pipeline=this._pipeline(device);
        const bg=device.createBindGroup({
            layout:pipeline.getBindGroupLayout(0),
            entries:[
                {binding:0,resource:{buffer:packedGpu}},
                {binding:1,resource:{buffer:scalesGpu}},
                {binding:2,resource:{buffer:out}},
                {binding:3,resource:{buffer:params}},
            ],
        });
        const enc=profileEncoder(device, "PLE row dequant");
        dispatchGrid(enc, pipeline, bg, Math.ceil(ids.length*this.width/256), 1, "ple-row-dequant");
        submitProfileEncoder(device, enc);

        // queue order guarantees later model dispatches see the completed data.
        packedGpu.destroy();
        scalesGpu.destroy();
        params.destroy();
        return out;
    }
}


/**
 * Full local PLE W4 shard reader.
 *
 * Consumes the manifest emitted by tools/build_ple_w4_full.py and a browser
 * FileList containing the 64 shard files. Only rows requested by the current
 * prompt/decode step are copied from the relevant shard(s).
 *
 * This deliberately keeps the already validated WGSL dequantization contract.
 * Remote fetch + persistent browser cache is the next transport layer; the
 * model runtime itself does not need to change for that.
 */
export class W4PleShardBundle extends W4PleValidationBundle {
    constructor(manifest, shardFiles) {
        // Parent owns the validated WGSL pipeline implementation. Its
        // validation-only rowIndex/files are unused by this subclass.
        super(
            {
                token_ids: [],
                width: manifest.width,
                group_size: manifest.quantization.group_size,
                packed_row_bytes: manifest.layout.packed_row_bytes,
                scale_row_bytes: manifest.layout.scale_row_bytes,
            },
            null,
            null
        );

        this.manifest = manifest;
        this.vocabSize = Number(manifest.vocab_size);
        this.rowsPerShard = Number(manifest.layout.rows_per_shard);
        this.shards = manifest.shards;
        this.fileByName = new Map(Array.from(shardFiles).map(file => [file.name, file]));

        const missing = this.shards
            .map(s => s.file)
            .filter(name => !this.fileByName.has(name));

        if (missing.length) {
            throw new Error(
                `PLE shard directory is incomplete: missing ${missing.length} file(s), first: ${missing[0]}`
            );
        }
    }

    static async fromFiles(manifestFile, shardFiles) {
        const manifest = JSON.parse(await manifestFile.text());

        if (manifest.format !== "gemma4-ple-w4-sharded-v1" || manifest.complete !== true) {
            throw new Error(
                `Unexpected/incomplete PLE shard manifest: ${manifest.format}`
            );
        }

        if (Number(manifest.width) !== 8960 || Number(manifest.quantization?.group_size) !== 32 || manifest.layout?.kind !== "row_sharded_packed_then_scales"
        ) {
            throw new Error("PLE shard manifest has unexpected geometry/layout.");
        }

        return new W4PleShardBundle(manifest, shardFiles);
    }

    _location(tokenId) {
        const id = Number(tokenId);

        if (!Number.isInteger(id) || id < 0 || id >= this.vocabSize) {
            throw new Error(
                `PLE token id out of range: ${tokenId}`
            );
        }

        const shardIndex = Math.floor(id / this.rowsPerShard);
        const shard = this.shards[shardIndex];

        if (!shard || id < shard.row_start || id >= shard.row_end) {
            throw new Error(
                `PLE shard manifest cannot resolve token ${id}.`
            );
        }

        return {
            shard,
            localRow: id - Number(shard.row_start),
        };
    }

    async rowsToGpu(device, ids) {
        const packedBytes = new Uint8Array(ids.length * this.packedRowBytes);
        const scaleBytes = new Uint8Array(ids.length * this.scaleRowBytes);

        // Group requests by shard so a prefill touching the same shard does
        // not needlessly create independent lookup bookkeeping.
        const requests = ids.map((id, outputRow) => ({
            id: Number(id),
            outputRow,
                ...this._location(id),
        })
        );

        await Promise.all(
            requests.map(async ({
                outputRow,
                shard,
                localRow,
            }) => {
                const file = this.fileByName.get(shard.file);
                const packedStart = Number(shard.packed_offset) + localRow * this.packedRowBytes;
                const scaleStart = Number(shard.scales_offset) + localRow * this.scaleRowBytes;

                const [pbuf, sbuf] = await Promise.all([
                    file
                        .slice(packedStart, packedStart + this.packedRowBytes)
                        .arrayBuffer(),

                    file
                        .slice(scaleStart, scaleStart + this.scaleRowBytes)
                        .arrayBuffer(),
                ]);

                packedBytes.set(new Uint8Array(pbuf), outputRow * this.packedRowBytes);

                scaleBytes.set(new Uint8Array(sbuf), outputRow * this.scaleRowBytes);
            })
        );

        return this._dequantRowsToGpu(device, ids.length, packedBytes, scaleBytes);
    }

}


const DEFAULT_REMOTE_CHUNK_BYTES = 32 * 1024 * 1024;

class RemoteRangeBlob {
    constructor(
        url,
        {
            chunkBytes = DEFAULT_REMOTE_CHUNK_BYTES,
            cacheName = "gemma4-model-cache-v1",
        } = {}
    ) {
        this.url = url;
        this.chunkBytes = chunkBytes;
        this.cacheName = cacheName;
        this.memory = new Map();
    }

    slice(start, end) {
        return {
            arrayBuffer: () => this.readRange(start, end - start),
        };
    }

    async _cache() {
        if (typeof caches === "undefined") {
            return null;
        }

        return caches.open(this.cacheName);
    }

    _key(index) {
        const encoded = encodeURIComponent(this.url);

        return new URL(
            `./__gemma4_cache__/range?src=${encoded}&chunk=${index}`,
            location.href
        ).href;
    }

    async _chunk(index) {
        if (this.memory.has(index)) {
            return this.memory.get(index);
        }

        const cache = await this._cache();
        const key = this._key(index);

        if (cache) {
            const hit = await cache.match(key);

            if (hit) {
                const buffer = await hit.arrayBuffer();

                this.memory.set(index, buffer);

                return buffer;
            }
        }

        const start = index * this.chunkBytes;
        const end = start + this.chunkBytes - 1;

        const response = await fetch(
            this.url,
            {
                headers: {
                    Range: `bytes=${start}-${end}`,
                },
                cache: "no-store",
            }
        );

        if (response.status !== 206) {
            throw new Error(
                `Remote CORE server did not honor HTTP Range ` + `(status ${response.status}). Expected 206 Partial Content: ${this.url}`
            );
        }

        const buffer = await response.arrayBuffer();

        this.memory.set(index, buffer);

        if (cache) {
            await cache.put(key, new Response(buffer.slice(0)));
        }

        return buffer;
    }

    async readRange(start, length) {
        if (length === 0) {
            return new ArrayBuffer(0);
        }

        const first = Math.floor(start / this.chunkBytes);
        const last = Math.floor((start + length - 1) / this.chunkBytes);

        const chunks = await Promise.all(
            Array.from(
                {
                    length: last - first + 1,
                },
                (_, i) => this._chunk(first + i)
            )
        );

        const out = new Uint8Array(length);

        let written = 0;

        for (let index = first; index <= last; ++index) {
            const chunk = new Uint8Array(chunks[index - first]);
            const chunkStart = index * this.chunkBytes;
            const sourceStart = Math.max(start - chunkStart, 0);
            const sourceEnd = Math.min(start + length - chunkStart, chunk.byteLength);
            const part = chunk.subarray(sourceStart, sourceEnd);

            out.set(part, written);

            written += part.byteLength;
        }

        if (written !== length) {
            throw new Error(
                `Remote range length mismatch: ${written} != ${length}`
            );
        }

        return out.buffer;
    }
}

class RemoteShardStore {
    constructor(
        baseUrl,
        {
            cacheName = "gemma4-model-cache-v1",
        } = {}
    ) {
        this.baseUrl = baseUrl.replace(/\/+$/, "");
        this.cacheName = cacheName;
        this.memory = new Map();
    }

    async _cache() {
        if (typeof caches === "undefined") {
            return null;
        }

        return caches.open(this.cacheName);
    }

    url(name) {
        return `${this.baseUrl}/${name}`;
    }

    async fileBuffer(name) {
        if (this.memory.has(name)) {
            return this.memory.get(name);
        }

        const url = this.url(name);
        const cache = await this._cache();

        if (cache) {
            const hit = await cache.match(url);

            if (hit) {
                const buffer = await hit.arrayBuffer();

                this.memory.set(name, buffer);

                return buffer;
            }
        }

        const response = await fetch(
            url,
            {
                cache: "no-store",
            }
        );

        if (!response.ok) {
            throw new Error(
                `Remote PLE shard fetch failed ${response.status}: ${url}`
            );
        }

        const buffer = await response.arrayBuffer();

        this.memory.set(name, buffer);

        if (cache) {
            await cache.put(url, new Response(buffer.slice(0)));
        }

        return buffer;
    }
}

export class RemoteW4PleShardBundle extends W4PleValidationBundle {
    constructor(manifest, pleBaseUrl) {
        super(
            {
                token_ids: [],
                width: manifest.width,
                group_size: manifest.quantization.group_size,
                packed_row_bytes: manifest.layout.packed_row_bytes,
                scale_row_bytes: manifest.layout.scale_row_bytes,
            },
            null,
            null
        );

        this.manifest = manifest;
        this.vocabSize = Number(manifest.vocab_size);
        this.rowsPerShard = Number(manifest.layout.rows_per_shard);
        this.shards = manifest.shards;
        this.store = new RemoteShardStore(pleBaseUrl);
    }

    static async fromUrl(manifestUrl) {
        const response = await fetch(
            manifestUrl,
            {
                cache: "no-store",
            }
        );

        if (!response.ok) {
            throw new Error(
                `Remote PLE manifest fetch failed ${response.status}: ${manifestUrl}`
            );
        }

        const manifest = await response.json();

        if (manifest.format !== "gemma4-ple-w4-sharded-v1" || manifest.complete !== true) {
            throw new Error(
                `Unexpected/incomplete PLE manifest: ${manifest.format}`
            );
        }

        const base = manifestUrl.replace(/\/[^/]*$/, "");

        return new RemoteW4PleShardBundle(manifest, base);
    }

    _location(tokenId) {
        const id = Number(tokenId);
        const shardIndex = Math.floor(id / this.rowsPerShard);
        const shard = this.shards[shardIndex];

        if (!shard) {
            throw new Error(
                `No PLE shard for token ${id}`
            );
        }

        return {
            shard,
            localRow: id - Number(shard.row_start),
        };
    }

    async rowsToGpu(device, ids) {
        const packedBytes = new Uint8Array(ids.length * this.packedRowBytes);
        const scaleBytes = new Uint8Array(ids.length * this.scaleRowBytes);

        await Promise.all(
            ids.map(async (id, outputRow) => {
                const {
                    shard,
                    localRow,
                } = this._location(id);

                const buffer = await this.store.fileBuffer(shard.file);
                const packedStart = Number(shard.packed_offset) + localRow * this.packedRowBytes;
                const scaleStart = Number(shard.scales_offset) + localRow * this.scaleRowBytes;

                packedBytes.set(
                    new Uint8Array(buffer, packedStart, this.packedRowBytes),
                    outputRow * this.packedRowBytes
                );

                scaleBytes.set(
                    new Uint8Array(buffer, scaleStart, this.scaleRowBytes),
                    outputRow * this.scaleRowBytes
                );
            })
        );

        return this._dequantRowsToGpu(device, ids.length, packedBytes, scaleBytes);
    }
}

export class CorePlusRemoteW4PleReader {
    constructor(coreReader, pleBundle) {
        this.coreReader = coreReader;
        this.pleBundle = pleBundle;
        this.pleName = "model.language_model.embed_tokens_per_layer.weight";

        this.header = {
            ...coreReader.header,
            [this.pleName]: {
                dtype: "W4_SHARDED_REMOTE",
                shape: [pleBundle.vocabSize, pleBundle.width],
                data_offsets: [0, 0],
            },
        };

        this.metadata = coreReader.metadata;
    }

    static async fromBaseUrl(baseUrl) {
        const root = baseUrl.replace(/\/+$/, "");
        const coreUrl = `${root}/core.safetensors`;
        const manifestUrl = `${root}/ple-w4/manifest.json`;

        const [coreReader, pleBundle] = await Promise.all([
            new SafeFileReader(new RemoteRangeBlob(coreUrl)).init(),

            RemoteW4PleShardBundle.fromUrl(manifestUrl),
        ]);

        return new CorePlusRemoteW4PleReader(coreReader, pleBundle);
    }

    info(name) {
        if (name === this.pleName) {
            return this.header[name];
        }

        return this.coreReader.info(name);
    }

    bytes(name) {
        if (name === this.pleName) {
            throw new Error("Raw PLE is unavailable in remote W4 mode.");
        }

        return this.coreReader.bytes(name);
    }

    rangeInTensor(name, offset, length) {
        if (name === this.pleName) {
            throw new Error("Raw PLE is unavailable in remote W4 mode.");
        }

        return this.coreReader.rangeInTensor(name, offset, length);
    }

    bf16(name) {
        if (name === this.pleName) {
            throw new Error("BF16 PLE is unavailable in remote W4 mode.");
        }

        return this.coreReader.bf16(name);
    }

    scalarBF16(name) {
        return this.coreReader.scalarBF16(name);
    }

    bf16Rows(name, ids) {
        if (name === this.pleName) {
            throw new Error("Use pleRowsToGpu() for quantized PLE.");
        }

        return this.coreReader.bf16Rows(name, ids);
    }

    pleRowsToGpu(device, ids) {
        return this.pleBundle.rowsToGpu(device, ids);
    }

    sourceFor(name) {
        return (name === this.pleName)
            ? "remote PLE W4 shards + Browser Cache"
            : "remote core.safetensors range cache";
    }
}

export class CorePlusW4PleShardReader {
    constructor(coreReader, pleBundle) {
        this.coreReader = coreReader;
        this.pleBundle = pleBundle;
        this.pleName = "model.language_model.embed_tokens_per_layer.weight";

        this.header = {
            ...coreReader.header,
        };

        this.header[this.pleName] = {
            dtype: "W4_SHARDED",
            shape: [pleBundle.vocabSize, pleBundle.width],
            data_offsets: [0, 0],
        };

        this.metadata = coreReader.metadata;
    }

    static async fromFiles(coreFile, manifestFile, shardFiles) {
        const [coreReader, pleBundle] = await Promise.all([
            new SafeFileReader(coreFile).init(),

            W4PleShardBundle.fromFiles(manifestFile, shardFiles),
        ]);

        if (coreReader.header["model.language_model.embed_tokens_per_layer.weight"]) {
            throw new Error("core.safetensors unexpectedly contains PLE.");
        }

        return new CorePlusW4PleShardReader(coreReader, pleBundle);
    }

    info(name) {
        if (name === this.pleName) {
            return this.header[name];
        }

        return this.coreReader.info(name);
    }

    bytes(name) {
        if (name === this.pleName) {
            throw new Error("Raw BF16 PLE is unavailable in W4 shard mode.");
        }

        return this.coreReader.bytes(name);
    }

    rangeInTensor(name, offset, length) {
        if (name === this.pleName) {
            throw new Error("Raw BF16 PLE is unavailable in W4 shard mode.");
        }

        return this.coreReader.rangeInTensor(name, offset, length);
    }

    bf16(name) {
        if (name === this.pleName) {
            throw new Error("BF16 PLE is unavailable in W4 shard mode.");
        }

        return this.coreReader.bf16(name);
    }

    scalarBF16(name) {
        return this.coreReader.scalarBF16(name);
    }

    bf16Rows(name, ids) {
        if (name === this.pleName) {
            throw new Error("Use pleRowsToGpu() for quantized PLE.");
        }

        return this.coreReader.bf16Rows(name, ids);
    }

    pleRowsToGpu(device, ids) {
        return this.pleBundle.rowsToGpu(device, ids);
    }

    sourceFor(name) {
        return (name === this.pleName) ? "PLE W4 full shards" : "core.safetensors";
    }

}

export class CorePlusW4PleReader {
    constructor(coreReader, pleBundle) {
        this.coreReader=coreReader;
        this.pleBundle=pleBundle;
        this.pleName="model.language_model.embed_tokens_per_layer.weight";
        this.header={...coreReader.header};
        // Synthetic metadata entry: enough for diagnostics/shape inspection.
        this.header[this.pleName]={
            dtype:"W4_VALIDATION",
            shape:[262144,pleBundle.width],
            data_offsets:[0,0],
        };
        this.metadata=coreReader.metadata;
    }

    static async fromFiles(coreFile, manifestFile, packedFile, scalesFile) {
        const [coreReader,pleBundle]=await Promise.all([
            new SafeFileReader(coreFile).init(),
            W4PleValidationBundle.fromFiles(manifestFile,packedFile,scalesFile),
        ]);
        if(coreReader.header["model.language_model.embed_tokens_per_layer.weight"]) {
            throw new Error("core.safetensors unexpectedly contains PLE.");
        }
        return new CorePlusW4PleReader(coreReader,pleBundle);
    }

    info(name) {
        if(name===this.pleName) return this.header[name];
        return this.coreReader.info(name);
    }
    bytes(name) {
        if(name===this.pleName) throw new Error("Raw BF16 PLE is unavailable in W4 mode.");
        return this.coreReader.bytes(name);
    }
    rangeInTensor(name,o,n) {
        if(name===this.pleName) throw new Error("Raw BF16 PLE is unavailable in W4 mode.");
        return this.coreReader.rangeInTensor(name,o,n);
    }
    bf16(name) {
        if(name===this.pleName) throw new Error("BF16 PLE is unavailable in W4 mode.");
        return this.coreReader.bf16(name);
    }
    scalarBF16(name) { return this.coreReader.scalarBF16(name); }
    bf16Rows(name,ids) {
        if(name===this.pleName) throw new Error("Use pleRowsToGpu() for quantized PLE.");
        return this.coreReader.bf16Rows(name,ids);
    }
    pleRowsToGpu(device,ids) {
        return this.pleBundle.rowsToGpu(device,ids);
    }
    sourceFor(name) {
        return name===this.pleName ? "PLE W4 validation bundle" : "core.safetensors";
    }
}

export function bf16ToF32(buffer) {
    const n=buffer.byteLength/2, out=new Float32Array(n), src=new DataView(buffer);
    const scratch=new ArrayBuffer(4), dv=new DataView(scratch);
    for(let i=0;i<n;i++) {
        dv.setUint32(0,src.getUint16(i*2,true)<<16,true);
        out[i]=dv.getFloat32(0,true);
    }
    return out;
}

const W4_SHADER = /* wgsl */`
struct P {
  m:u32, in_dim:u32, out_dim:u32, packed_in:u32,
  groups:u32, group_size:u32, words_per_group:u32, total:u32,
};
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<u32>;
@group(0) @binding(2) var<storage,read> s:array<u32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
@group(0) @binding(4) var<uniform> p:P;
fn scale_at(i:u32)->f32 {
  let word=s[i>>1u]; let sh=(i&1u)*16u;
  return bitcast<f32>(((word>>sh)&0xffffu)<<16u);
}
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){
    let o=g.x*16u+lane/8u;
    let r=g.y;
    let part=lane%8u;
    var acc=0.0;
    if(o<p.out_dim){
        for(var wordIndex=part;wordIndex<p.packed_in;wordIndex+=8u){
            let sc=scale_at(o*p.groups+wordIndex/p.words_per_group);
            let word=w[o*p.packed_in+wordIndex];
            for(var k=0u;k<8u;k+=1u){
                let q=i32((word>>(k*4u))&15u)-8;
                acc+=x[r*p.in_dim+wordIndex*8u+k]*f32(q)*sc;
            }
        }
    }
    sums[lane]=acc;
    workgroupBarrier();
    for(var stride=4u;stride>0u;stride/=2u){
        if(part<stride){sums[lane]+=sums[lane+stride];}
        workgroupBarrier();
    }
    if(part==0u && o<p.out_dim){y[r*p.out_dim+o]=sums[lane];}
}`;


// Decode-only paired W4 projection. Separate weights preserve original QAT layout.
function pairedW4Shader(activate) {
    return /* wgsl */`
struct P { m:u32, in_dim:u32, out_dim:u32, packed_in:u32,
    groups:u32, group_size:u32, words_per_group:u32, total:u32 };
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> wa:array<u32>;
@group(0) @binding(2) var<storage,read> sa:array<u32>;
@group(0) @binding(3) var<storage,read> wb:array<u32>;
@group(0) @binding(4) var<storage,read> sb:array<u32>;
@group(0) @binding(5) var<storage,read_write> ya:array<f32>;
${activate ? '' : '@group(0) @binding(6) var<storage,read_write> yb:array<f32>;'}
@group(0) @binding(${activate ? 6 : 7}) var<uniform> p:P;
var<workgroup> a:array<f32,128>;
var<workgroup> b:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let o=g.x*16u+lane/8u;
    let r=g.y;
    let part=lane%8u;
    var aa=0.0;
    var bb=0.0;
    if(o<p.out_dim) {
        for(var wi=part;wi<p.packed_in;wi+=8u) {
            let si=o*p.groups+wi/p.words_per_group;
            let shift=(si&1u)*16u;
            let ca=bitcast<f32>(((sa[si>>1u]>>shift)&65535u)<<16u);
            let cb=bitcast<f32>(((sb[si>>1u]>>shift)&65535u)<<16u);
            let pa=wa[o*p.packed_in+wi];
            let pb=wb[o*p.packed_in+wi];
            for(var k=0u;k<8u;k+=1u) {
                let v=x[r*p.in_dim+wi*8u+k];
                aa+=v*f32(i32((pa>>(k*4u))&15u)-8)*ca;
                bb+=v*f32(i32((pb>>(k*4u))&15u)-8)*cb;
            }
        }
    }
    a[lane]=aa;
    b[lane]=bb;
    workgroupBarrier();
    for(var stride=4u;stride>0u;stride/=2u) {
        if(part<stride) { a[lane]+=a[lane+stride]; b[lane]+=b[lane+stride]; }
        workgroupBarrier();
    }
    if(part==0u && o<p.out_dim) {
        let i=r*p.out_dim+o;
        ${activate ? `let z=a[lane];
        let t=tanh(clamp(0.7978845608028654*(z+0.044715*z*z*z),-10.0,10.0));
        ya[i]=(0.5*z*(1.0+t))*b[lane];` : 'ya[i]=a[lane]; yb[i]=b[lane];'}
    }
}`;
}
const W4_PAIR_SHADER=pairedW4Shader(false);
const W4_GATE_SHADER=pairedW4Shader(true);

const W4_VECTOR_SHADER = W4_SHADER.replace("var<workgroup> sums:", `
// Body uses offset binary (nibble - 8), not signed two's complement.
fn body4(word:u32)->vec4<f32> {
    return vec4<f32>(vec4<u32>(word,word>>4u,word>>8u,word>>12u)&vec4<u32>(15u))-vec4<f32>(8.0);
}
var<workgroup> sums:`).replace(
    `for(var k=0u;k<8u;k+=1u){
                let q=i32((word>>(k*4u))&15u)-8;
                acc+=x[r*p.in_dim+wordIndex*8u+k]*f32(q)*sc;
            }`,
    `let i=r*p.in_dim+wordIndex*8u;
            let lo=vec4<f32>(x[i],x[i+1u],x[i+2u],x[i+3u]);
            let hi=vec4<f32>(x[i+4u],x[i+5u],x[i+6u],x[i+7u]);
            acc+=(dot(lo,body4(word))+dot(hi,body4(word>>16u)))*sc;`
);
function vectorPairShader(activate) {
    return pairedW4Shader(activate).replace("var<workgroup> a:", `
// Body uses offset binary (nibble - 8), not signed two's complement.
fn body4(word:u32)->vec4<f32> {
    return vec4<f32>(vec4<u32>(word,word>>4u,word>>8u,word>>12u)&vec4<u32>(15u))-vec4<f32>(8.0);
}
var<workgroup> a:`).replace(
        `for(var k=0u;k<8u;k+=1u) {
                let v=x[r*p.in_dim+wi*8u+k];
                aa+=v*f32(i32((pa>>(k*4u))&15u)-8)*ca;
                bb+=v*f32(i32((pb>>(k*4u))&15u)-8)*cb;
            }`,
        `let i=r*p.in_dim+wi*8u;
            let lo=vec4<f32>(x[i],x[i+1u],x[i+2u],x[i+3u]);
            let hi=vec4<f32>(x[i+4u],x[i+5u],x[i+6u],x[i+7u]);
            aa+=(dot(lo,body4(pa))+dot(hi,body4(pa>>16u)))*ca;
            bb+=(dot(lo,body4(pb))+dot(hi,body4(pb>>16u)))*cb;`
    );
}
const W4_PAIR_VECTOR_SHADER=vectorPairShader(false);
const W4_GATE_VECTOR_SHADER=vectorPairShader(true);


// Uniforms are immutable for their entire lifetime. Cache hits never write GPU memory.
// At capacity, callers own a transient buffer and release it after queue submission.
export class ImmutableUniformCache {
    constructor(device, limit=2048) {
        this.device=device;
        this.limit=limit;
        this.buffers=new Map();
        this.hits=0;
        this.misses=0;
        this.transient=0;
    }
    get(bytes, garbage) {
        const key=Array.from(new Uint32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4)).join(',');
        const cached=this.buffers.get(key);
        if(cached) { this.hits++; return cached; }
        this.misses++;
        const buffer=uploadBytes(this.device,bytes,U.UNIFORM,"immutable-params");
        if(this.buffers.size<this.limit) this.buffers.set(key,buffer);
        else { this.transient++; garbage.push(buffer); }
        return buffer;
    }
    summary() { return {entries:this.buffers.size,hits:this.hits,misses:this.misses,transient:this.transient}; }
    dispose() { for(const b of this.buffers.values()) b.destroy(); this.buffers.clear(); }
}

// Identity-keyed bounded cache. A buffer with a new identity can never hit an old binding.
export class BindCache {
    constructor(device,limit=2048) {
        this.device=device;
        this.limit=limit;
        this.ids=new WeakMap();
        this.next=1;
        this.entries=new Map();
        this.layouts=new WeakMap();
        this.hits=0;
        this.misses=0;
    }
    id(object) {
        if(!this.ids.has(object)) this.ids.set(object,this.next++);
        return this.ids.get(object);
    }
    get(pipe,buffers) {
        const key=[this.id(pipe),...buffers.map(b=>this.id(b))].join(',');
        const old=this.entries.get(key);
        if(old) { this.hits++; this.entries.delete(key); this.entries.set(key,old); return old; }
        this.misses++;
        let layout=this.layouts.get(pipe);
        if(!layout) { layout=pipe.getBindGroupLayout(0); this.layouts.set(pipe,layout); }
        const bind=this.device.createBindGroup({layout,entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
        this.entries.set(key,bind);
        if(this.entries.size>this.limit) this.entries.delete(this.entries.keys().next().value);
        return bind;
    }
    clear() { this.entries.clear(); }
    summary() { return {entries:this.entries.size,hits:this.hits,misses:this.misses}; }
}

// Eight input rows share a 16-output by 64-input dequantized tile.
const W4_TILED_SHADER = /* wgsl */`
struct P {
    m:u32, in_dim:u32, out_dim:u32, packed_in:u32,
    groups:u32, group_size:u32, words_per_group:u32, total:u32,
};
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<u32>;
@group(0) @binding(2) var<storage,read> s:array<u32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
@group(0) @binding(4) var<uniform> p:P;
var<workgroup> xt:array<f32,512>;
var<workgroup> wt:array<f32,1024>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row = g.y * 8u + lane / 16u;
    let col = g.x * 16u + lane % 16u;
    var acc = 0.0;
    for (var base = 0u; base < p.in_dim; base += 64u) {
        for (var i = lane; i < 512u; i += 128u) {
            let r = g.y * 8u + i / 64u;
            let k = base + i % 64u;
            var a = 0.0;
            if (r < p.m && k < p.in_dim) { a = x[r * p.in_dim + k]; }
            xt[i] = a;
        }
        let o = g.x * 16u + lane / 8u;
        let wi = base / 8u + lane % 8u;
        var word = 0u;
        var sc = 0.0;
        if (o < p.out_dim && wi < p.packed_in) {
            word = w[o * p.packed_in + wi];
            let si = o * p.groups + wi / p.words_per_group;
            sc = bitcast<f32>(((s[si / 2u] >> ((si % 2u) * 16u)) & 65535u) << 16u);
        }
        for (var j = 0u; j < 8u; j++) {
            wt[lane * 8u + j] = f32(i32((word >> (4u * j)) & 15u) - 8) * sc;
        }
        workgroupBarrier();
        for (var k = 0u; k < 64u; k++) {
            acc += xt[(lane / 16u) * 64u + k] * wt[(lane % 16u) * 64u + k];
        }
        workgroupBarrier();
    }
    if (row < p.m && col < p.out_dim) { y[row * p.out_dim + col] = acc; }
}`;

// Experimental row tiling: retain 128 lanes and the original W tile.
// Each lane accumulates 2 or 4 output rows, in the original K order.
export function makePrefillTileShader(tileRows) {
    if (![16, 32].includes(tileRows)) throw new Error("Unsupported prefill tile");
    const count = tileRows / 8;
    const parts = Array.from({length: count}, (_, i) => i);
    return W4_TILED_SHADER
        .replace("array<f32,512>", `array<f32,${tileRows * 64}>`)
        .replace("g.y * 8u + lane / 16u", `g.y * ${tileRows}u + lane / 16u`)
        .replace("var acc = 0.0;", parts.map(i => `var acc${i} = 0.0;`).join("\n    "))
        .replace("i < 512u", `i < ${tileRows * 64}u`)
        .replace("g.y * 8u + i / 64u", `g.y * ${tileRows}u + i / 64u`)
        .replace("acc += xt[(lane / 16u) * 64u + k] * wt[(lane % 16u) * 64u + k];", ("let weight = wt[(lane % 16u) * 64u + k];\n            " + parts.map(i =>
            `acc${i} += xt[(lane / 16u + ${i * 8}u) * 64u + k] * weight;`
        ).join("\n            ")))
        .replace("if (row < p.m && col < p.out_dim) { y[row * p.out_dim + col] = acc; }", parts.map(i =>
            `if (row + ${i * 8}u < p.m && col < p.out_dim) { y[(row + ${i * 8}u) * p.out_dim + col] = acc${i}; }`
        ).join("\n    "));
}

// Experimental 16-row Gate/Up fusion. Each lane owns two rows and one output.
// Two independent W4 tiles share the same activation tile; no global intermediates.
export const W4_TILED_GATE16_SHADER = /* wgsl */`
struct P {
    m:u32, in_dim:u32, out_dim:u32, packed_in:u32,
    groups:u32, group_size:u32, words_per_group:u32, total:u32,
};
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> wg:array<u32>;
@group(0) @binding(2) var<storage,read> sg:array<u32>;
@group(0) @binding(3) var<storage,read> wu:array<u32>;
@group(0) @binding(4) var<storage,read> su:array<u32>;
@group(0) @binding(5) var<storage,read_write> y:array<f32>;
@group(0) @binding(6) var<uniform> p:P;
var<workgroup> xt:array<f32,1024>;
var<workgroup> gt:array<f32,1024>;
var<workgroup> ut:array<f32,1024>;

fn activated(gate:f32, up:f32) -> f32 {
    let z = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate);
    let t = tanh(clamp(z, -10.0, 10.0));
    let gelu = 0.5 * gate * (1.0 + t);
    return gelu * up;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row = g.y * 16u + lane / 16u;
    let col = g.x * 16u + lane % 16u;
    var ag0 = 0.0;
    var ag1 = 0.0;
    var au0 = 0.0;
    var au1 = 0.0;
    for (var base = 0u; base < p.in_dim; base += 64u) {
        for (var i = lane; i < 1024u; i += 128u) {
            let r = g.y * 16u + i / 64u;
            let k = base + i % 64u;
            var a = 0.0;
            if (r < p.m && k < p.in_dim) { a = x[r * p.in_dim + k]; }
            xt[i] = a;
        }
        let o = g.x * 16u + lane / 8u;
        let wi = base / 8u + lane % 8u;
        var wordG = 0u;
        var wordU = 0u;
        var scaleG = 0.0;
        var scaleU = 0.0;
        if (o < p.out_dim && wi < p.packed_in) {
            wordG = wg[o * p.packed_in + wi];
            wordU = wu[o * p.packed_in + wi];
            let si = o * p.groups + wi / p.words_per_group;
            scaleG = bitcast<f32>(((sg[si / 2u] >> ((si % 2u) * 16u)) & 65535u) << 16u);
            scaleU = bitcast<f32>(((su[si / 2u] >> ((si % 2u) * 16u)) & 65535u) << 16u);
        }
        for (var j = 0u; j < 8u; j++) {
            gt[lane * 8u + j] = f32(i32((wordG >> (4u * j)) & 15u) - 8) * scaleG;
            ut[lane * 8u + j] = f32(i32((wordU >> (4u * j)) & 15u) - 8) * scaleU;
        }
        workgroupBarrier();
        for (var k = 0u; k < 64u; k++) {
            let a0 = xt[(lane / 16u) * 64u + k];
            let a1 = xt[(lane / 16u + 8u) * 64u + k];
            let weightG = gt[(lane % 16u) * 64u + k];
            let weightU = ut[(lane % 16u) * 64u + k];
            ag0 += a0 * weightG;
            ag1 += a1 * weightG;
            au0 += a0 * weightU;
            au1 += a1 * weightU;
        }
        workgroupBarrier();
    }
    if (row < p.m && col < p.out_dim) {
        y[row * p.out_dim + col] = activated(ag0, au0);
    }
    if (row + 8u < p.m && col < p.out_dim) {
        y[(row + 8u) * p.out_dim + col] = activated(ag1, au1);
    }
}`;

// Experimental prefill variants. All keep 16 input rows and 128 lanes.
export const PREFILL_VARIANTS = Object.freeze({
    packed: {k: 64, n: 16, vector: true, dot: false},
    wide: {k: 32, n: 32, vector: false, dot: false},
    deep: {k: 128, n: 8, vector: false, dot: false},
    widePacked: {k: 32, n: 32, vector: true, dot: false},
    deepPacked: {k: 128, n: 8, vector: true, dot: false},
    dot4: {k: 64, n: 16, vector: true, dot: true},
    wideDot4: {k: 32, n: 32, vector: true, dot: true}
});

export function makePrefillVariantShader(config, fused) {
    const {k, n, vector, dot} = config;
    const count = 16 * n / 128;
    const words = n * k / 8;
    const stride = 128 / n;
    const header = (fused ? W4_TILED_GATE16_SHADER : W4_TILED_SHADER).split('var<workgroup> xt:')[0];
    const weights = fused ? ['G', 'U'] : ['W'];
    const declarations = weights.map(w => `var<workgroup> t${w}:array<f32,${n * k}>;`).join('\n');
    const acc = weights.flatMap(w => Array.from({length: count}, (_, i) => `var a${w}${i} = 0.0;`)).join('\n    ');
    const loads = weights.map(w => {
        const weight = fused ? (w === 'G' ? 'wg' : 'wu') : 'w';
        const scale = fused ? (w === 'G' ? 'sg' : 'su') : 's';
        const unpack = vector ? `
            for (var j = 0u; j < 8u; j += 4u) {
                let shifts = vec4<u32>(j, j+1u, j+2u, j+3u) * 4u;
                let q = vec4<f32>(vec4<i32>((vec4<u32>(word${w}) >> shifts) & vec4<u32>(15u)) - vec4<i32>(8));
                let v = q * sc${w};
                t${w}[i*8u+j] = v.x;
                t${w}[i*8u+j+1u] = v.y;
                t${w}[i*8u+j+2u] = v.z;
                t${w}[i*8u+j+3u] = v.w;
            }` : `
            for (var j = 0u; j < 8u; j++) {
                t${w}[i*8u+j] = f32(i32((word${w} >> (4u*j)) & 15u) - 8) * sc${w};
            }`;
        return `
            var word${w} = 0u;
            var sc${w} = 0.0;
            if (o < p.out_dim && wi < p.packed_in) {
                word${w} = ${weight}[o*p.packed_in+wi];
                let si = o*p.groups + wi/p.words_per_group;
                sc${w} = bitcast<f32>(((${scale}[si/2u] >> ((si%2u)*16u)) & 65535u) << 16u);
            }
            ${unpack}`;
    }).join('\n');
    const vec = (name, idx) => `vec4<f32>(${[0,1,2,3].map(i => `${name}[${idx}+${i}u]`).join(', ')})`;
    const math = weights.map(w => {
        const wi = `(lane % ${n}u)*${k}u + j`;
        return `let weight${w} = ${dot ? vec('t'+w, wi) : `t${w}[${wi}]`};\n` + Array.from({length: count}, (_, i) => {
            const xi = `(lane / ${n}u + ${i * stride}u)*${k}u + j`;
            return `            a${w}${i} += ${dot ? `dot(${vec('xt', xi)}, weight${w})` : `xt[${xi}] * weight${w}`};`;
        }).join('\n');
    }).join('\n            ');
    const store = Array.from({length: count}, (_, i) => {
        const value = fused ? `activated(aG${i}, aU${i})` : `aW${i}`;
        return `if (row + ${i * stride}u < p.m && col < p.out_dim) { y[(row+${i * stride}u)*p.out_dim+col] = ${value}; }`;
    }).join('\n    ');
    const activation = fused ? W4_TILED_GATE16_SHADER.split('fn activated(')[1].split('@compute')[0] : '';
    return `${header}
var<workgroup> xt:array<f32,${16*k}>;
${declarations}
${fused ? 'fn activated(' + activation : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row = g.y * 16u + lane / ${n}u;
    let col = g.x * ${n}u + lane % ${n}u;
    ${acc}
    for (var base = 0u; base < p.in_dim; base += ${k}u) {
        for (var i = lane; i < ${16*k}u; i += 128u) {
            let r = g.y*16u + i/${k}u;
            let ki = base + i%${k}u;
            var a = 0.0;
            if (r < p.m && ki < p.in_dim) { a = x[r*p.in_dim+ki]; }
            xt[i] = a;
        }
        for (var i = lane; i < ${words}u; i += 128u) {
            let o = g.x*${n}u + i/${k/8}u;
            let wi = base/8u + i%${k/8}u;
            ${loads}
        }
        workgroupBarrier();
        for (var j = 0u; j < ${k}u; j += ${dot ? 4 : 1}u) {
            ${math}
        }
        workgroupBarrier();
    }
    ${store}
}`;
}

// Each record is [maximum, minimum, lowest index attaining maximum, invalid count].
// Float32 represents every token ID and count exactly at Gemma 4 vocabulary size.
const ARGMAX_COMMON = /* wgsl */`
@group(0) @binding(0) var<storage,read> src:array<f32>;
@group(0) @binding(1) var<storage,read_write> dst:array<f32>;
var<workgroup> records:array<vec4<f32>,256>;
fn identity() -> vec4<f32> {
    return vec4<f32>(-3.402823466e38, 3.402823466e38, 16777216.0, 0.0);
}
fn combine(a:vec4<f32>, b:vec4<f32>) -> vec4<f32> {
    var best = a.z;
    if (b.x > a.x || (b.x == a.x && b.z < a.z)) { best = b.z; }
    return vec4<f32>(max(a.x,b.x), min(a.y,b.y), best, a.w+b.w);
}
`;
const ARGMAX_FIRST_SHADER = ARGMAX_COMMON + /* wgsl */`
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let i = g.x * 256u + lane;
    var a = identity();
    if (i < arrayLength(&src)) {
        let v = src[i];
        // Bit test detects NaN and both infinities, including under relaxed FP optimizations.
        if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { a.w = 1.0; }
        else { a = vec4<f32>(v,v,f32(i),0.0); }
    }
    records[lane] = a;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (lane < stride) { records[lane] = combine(records[lane],records[lane+stride]); }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let r = records[0];
        dst[g.x*4u] = r.x; dst[g.x*4u+1u] = r.y;
        dst[g.x*4u+2u] = r.z; dst[g.x*4u+3u] = r.w;
    }
}`;
const ARGMAX_FINAL_SHADER = ARGMAX_COMMON + /* wgsl */`
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane:u32) {
    var a = identity();
    for (var i = lane; i < arrayLength(&src)/4u; i += 256u) {
        let b = i*4u;
        a = combine(a,vec4<f32>(src[b],src[b+1u],src[b+2u],src[b+3u]));
    }
    records[lane] = a;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (lane < stride) { records[lane] = combine(records[lane],records[lane+stride]); }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let r = records[0];
        dst[0] = r.x; dst[1] = r.y; dst[2] = r.z; dst[3] = r.w;
    }
}`;

// Only GPU-written scratch is pooled, never persistent weights, KV, or CPU uploads.
// Release happens after submission, so later commands using the same buffer are
// ordered on the same GPU queue. No queue.writeBuffer is used on pooled buffers.
export class ScratchPool {
    constructor(device, limit = 32 * 1024 * 1024) {
        this.device = device;
        this.limit = limit;
        this.free = new Map();
        this.live = new Set();
        this.retainedBytes = 0;
        this.created = 0;
        this.reused = 0;
    }
    acquire(bytes, label) {
        bytes = align4(bytes);
        const bucket = this.free.get(bytes);
        let buffer;
        if (bucket?.length) {
            buffer = bucket.pop();
            if (!bucket.length) this.free.delete(bytes);
            this.retainedBytes -= bytes;
            this.reused++;
        } else {
            buffer = createBuffer(this.device,bytes,U.STORAGE|U.COPY_SRC|U.COPY_DST,label);
            this.created++;
        }
        this.live.add(buffer);
        return buffer;
    }
    release(buffer) {
        if (!this.live.delete(buffer)) return false;
        if (this.retainedBytes + buffer.size > this.limit) {
            buffer.destroy();
            return true;
        }
        let bucket = this.free.get(buffer.size);
        if (!bucket) { bucket = []; this.free.set(buffer.size,bucket); }
        bucket.push(buffer);
        this.retainedBytes += buffer.size;
        return true;
    }
    trim() {
        for (const bucket of this.free.values()) for (const buffer of bucket) buffer.destroy();
        this.free.clear();
        this.retainedBytes = 0;
    }
    summary() {
        return {created:this.created,reused:this.reused,retainedBytes:this.retainedBytes,live:this.live.size};
    }
    dispose() {
        this.trim();
        for (const buffer of this.live) buffer.destroy();
        this.live.clear();
    }
}

export function decodeArgmax(record, vocab) {
    const [max,min,tokenId,invalid] = record;
    if (!Number.isInteger(invalid) || invalid !== 0 || !Number.isFinite(max) || !Number.isFinite(min)) {
        throw new Error(`Non-finite or invalid GPU logits: ${invalid}/${vocab}`);
    }
    if (max <= min) throw new Error(`Degenerate GPU logits: min=${min}, max=${max}`);
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= vocab) throw new Error("Invalid GPU argmax token ID");
    return {nextTokenId:tokenId, value:max, min};
}

const RMS_SHADER=/* wgsl */`
struct P { rows:u32, width:u32, has_scale:u32, _pad:u32, eps:f32, _a:f32, _b:f32, _c:f32 };
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> scale:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=g.x;
    let base=row*p.width;
    var ss=0.0;
    for(var d=lane;d<p.width;d+=128u){let v=x[base+d];ss+=v*v;}
    sums[lane]=ss;
    workgroupBarrier();
    for(var stride=64u;stride>0u;stride/=2u){
        if(lane<stride){sums[lane]+=sums[lane+stride];}
        workgroupBarrier();
    }
    let inv=inverseSqrt(sums[0]/f32(p.width)+p.eps);
    for(var d=lane;d<p.width;d+=128u){
        var sc=1.0;
        if(p.has_scale!=0u){sc=scale[d];}
        y[base+d]=x[base+d]*inv*sc;
    }
}`;

const ADD_SCALE_SHADER=/* wgsl */`
struct P{ n:u32, _0:u32,_1:u32,_2:u32, scale:f32,_3:f32,_4:f32,_5:f32 };
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>){let i=g.x;if(i<p.n){y[i]=(a[i]+b[i])*p.scale;}}
`;

const SCALE_SHADER=/* wgsl */`
struct P{ n:u32,_0:u32,_1:u32,_2:u32, scale:f32,_3:f32,_4:f32,_5:f32 };
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
@group(0) @binding(2) var<uniform> p:P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>){let i=g.x;if(i<p.n){y[i]=a[i]*p.scale;}}
`;

const GELU_MUL_SHADER=/* wgsl */`
struct P{n:u32,_0:u32,_1:u32,_2:u32};
@group(0) @binding(0) var<storage,read> gate:array<f32>;
@group(0) @binding(1) var<storage,read> up:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>){
 let i=g.x;if(i>=p.n){return;} let x=gate[i];
 let c=0.7978845608028654;
 let z=c*(x+0.044715*x*x*x);
 // Some WebGPU backends can produce NaN for tanh() at very large
 // magnitudes even though mathematically tanh(z) is already saturated.
 // Clamping at ±10 changes GELU by a negligible amount while avoiding
 // backend exp overflow / Inf-over-Inf behavior.
 let t=tanh(clamp(z,-10.0,10.0));
 let gelu=0.5*x*(1.0+t);
 y[i]=gelu*up[i];
}`;

const GELU_PLE_SHADER=/* wgsl */`
struct P{rows:u32,layer:u32,width:u32,total:u32};
@group(0) @binding(0) var<storage,read> gate:array<f32>;
@group(0) @binding(1) var<storage,read> ple:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g:vec3<u32>){
 let i=g.x;if(i>=p.total){return;} let row=i/p.width; let d=i%p.width; let x=gate[i];
 let c=0.7978845608028654;
 let z=c*(x+0.044715*x*x*x);
 let t=tanh(clamp(z,-10.0,10.0));
 let gelu=0.5*x*(1.0+t);
 y[i]=gelu*ple[row*(35u*p.width)+p.layer*p.width+d];
}`;

const NORM_ROPE_SHADER=/* wgsl */`
struct P{
 rows:u32,heads:u32,hd:u32,pos0:u32,
 rope_angles:u32,total:u32,_0:u32,_1:u32,
 eps:f32,base:f32,_2:f32,_3:f32
};
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> scale:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){
    let row=g.x/p.heads;
    let baseidx=g.x*p.hd;
    var ss=0.0;
    for(var d=lane;d<p.hd;d+=128u){let v=x[baseidx+d];ss+=v*v;}
    sums[lane]=ss;
    workgroupBarrier();
    for(var stride=64u;stride>0u;stride/=2u){
        if(lane<stride){sums[lane]+=sums[lane+stride];}
        workgroupBarrier();
    }
    let inv=inverseSqrt(sums[0]/f32(p.hd)+p.eps);
    let half=p.hd/2u;
    for(var d=lane;d<half;d+=128u){
        let a=x[baseidx+d]*inv*scale[d];
        let b=x[baseidx+d+half]*inv*scale[d+half];
        var sn=0.0;var cs=1.0;
        if(d<p.rope_angles){
            let theta=f32(p.pos0+row)/pow(p.base,2.0*f32(d)/f32(p.hd));
            sn=sin(theta);cs=cos(theta);
        }
        y[baseidx+d]=a*cs-b*sn;
        y[baseidx+d+half]=b*cs+a*sn;
    }
}`;

const QK_SHADER=/* wgsl */`
struct P{qrows:u32,heads:u32,hd:u32,keylen:u32,qpos0:u32,sliding:u32,window:u32,total:u32};
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read_write> logits:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3<u32>){
 let i=g.x;if(i>=p.total){return;}
 let key=i%p.keylen; let t=i/p.keylen; let head=t%p.heads; let qr=t/p.heads;
 let qp=p.qpos0+qr;
 var valid=key<=qp;
 if(p.sliding!=0u){valid=valid && (key+p.window)>qp;}
 if(!valid){logits[i]=-1e30;return;}
 let qb=qr*p.heads*p.hd+head*p.hd; let kb=key*p.hd; var acc=0.0;
 for(var d=0u;d<p.hd;d=d+1u){acc=acc+q[qb+d]*k[kb+d];}
 logits[i]=acc;
}`;

const SOFTMAX_SHADER=/* wgsl */`
struct P{rows:u32,width:u32,_0:u32,_1:u32};
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
@group(0) @binding(2) var<uniform> p:P;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3<u32>){
 let r=g.x;if(r>=p.rows){return;}let b=r*p.width;var mx=-3.4e38;
 for(var i=0u;i<p.width;i=i+1u){mx=max(mx,x[b+i]);}
 var ss=0.0;for(var i=0u;i<p.width;i=i+1u){ss=ss+exp(x[b+i]-mx);}
 for(var i=0u;i<p.width;i=i+1u){y[b+i]=exp(x[b+i]-mx)/ss;}
}`;

const ATTN_OUT_SHADER=/* wgsl */`
struct P{qrows:u32,heads:u32,hd:u32,keylen:u32,total:u32,_0:u32,_1:u32,_2:u32};
@group(0) @binding(0) var<storage,read> probs:array<f32>;
@group(0) @binding(1) var<storage,read> v:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3<u32>){
 let i=g.x;if(i>=p.total){return;}let d=i%p.hd;let t=i/p.hd;let h=t%p.heads;let qr=t/p.heads;
 let pb=(qr*p.heads+h)*p.keylen;var acc=0.0;
 for(var k=0u;k<p.keylen;k=k+1u){acc=acc+probs[pb+k]*v[k*p.hd+d];}
 y[i]=acc;
}`;

const PLE_MIX_SHADER=/* wgsl */`
struct P{n:u32,_0:u32,_1:u32,_2:u32,scale:f32,_3:f32,_4:f32,_5:f32};
@group(0) @binding(0) var<storage,read> proj:array<f32>;
@group(0) @binding(1) var<storage,read> normscale:array<f32>;
@group(0) @binding(2) var<storage,read> tokenple:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
@group(0) @binding(4) var<uniform> p:P;
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32){
    let b=g.x*256u;
    if(b>=p.n){return;}
    let a=proj[b+lane];let c=proj[b+lane+128u];
    sums[lane]=a*a+c*c;
    workgroupBarrier();
    for(var stride=64u;stride>0u;stride/=2u){
        if(lane<stride){sums[lane]+=sums[lane+stride];}
        workgroupBarrier();
    }
    let inv=inverseSqrt(sums[0]/256.0+1e-6);
    for(var d=lane;d<256u;d+=128u){
        let n=proj[b+d]*inv*normscale[d];
        y[b+d]=(n+tokenple[b+d]*16.0)*0.7071067811865476;
    }
}`;

const BF16_HEAD_SHADER=/* wgsl */`
struct P{in_dim:u32,rows:u32,out_offset:u32,total:u32,scale:f32,softcap:f32,_0:f32,_1:f32};
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<u32>;
@group(0) @binding(2) var<storage,read_write> out:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
fn bf(i:u32)->f32{let z=w[i>>1u];let sh=(i&1u)*16u;return bitcast<f32>(((z>>sh)&65535u)<<16u);}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3<u32>){
 let r=g.x;if(r>=p.rows){return;}var acc=0.0;let b=r*p.in_dim;
 for(var k=0u;k<p.in_dim;k=k+1u){acc=acc+x[k]*bf(b+k);}
 let raw=acc*p.scale;out[p.out_offset+r]=tanh(clamp(raw/p.softcap,-10.0,10.0))*p.softcap;
}`;

const ONLINE_ATTN_SHADER = /* wgsl */`
struct P { heads:u32, hd:u32, pos0:u32, window:u32, capacity:u32, sliding:u32, _0:u32, _1:u32 };
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
@group(0) @binding(4) var<uniform> p:P;
var<workgroup> scores:array<f32,64>;
var<workgroup> weights:array<f32,64>;
var<workgroup> state:array<f32,3>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let qp = p.pos0 + g.x;
    let qb = (g.x * p.heads + g.y) * p.hd;
    var first = 0u;
    if (p.sliding != 0u && qp + 1u > p.window) { first = qp + 1u - p.window; }
    var accum:array<f32,8>;
    for (var j=0u; j<8u; j++) { accum[j]=0.0; }
    if (lane==0u) { state[0]=-3.4e38; state[1]=0.0; state[2]=0.0; }
    workgroupBarrier();
    for (var base=first; base<=qp; base+=64u) {
        let count=min(64u,qp-base+1u);
        let key=base+lane;
        var score=-3.4e38;
        if (lane<count) {
            score=0.0;
            let kb=(key%p.capacity)*p.hd;
            for (var d=0u; d<p.hd; d++) { score+=q[qb+d]*k[kb+d]; }
        }
        scores[lane]=score;
        workgroupBarrier();
        if (lane==0u) {
            var m=state[0];
            for (var j=0u;j<count;j++) { m=max(m,scores[j]); }
            let correction=exp(state[0]-m);
            var sum=state[1]*correction;
            for (var j=0u;j<count;j++) {
                let w=exp(scores[j]-m);
                weights[j]=w;
                sum+=w;
            }
            state[0]=m; state[1]=sum; state[2]=correction;
        }
        workgroupBarrier();
        for (var j=0u;j<8u;j++) {
            let d=lane+j*64u;
            if (d<p.hd) {
                var a=accum[j]*state[2];
                for (var t=0u;t<count;t++) {
                    a+=weights[t]*v[((base+t)%p.capacity)*p.hd+d];
                }
                accum[j]=a;
            }
        }
        workgroupBarrier();
    }
    for (var j=0u;j<8u;j++) {
        let d=lane+j*64u;
        if (d<p.hd) { y[qb+d]=accum[j]/state[1]; }
    }
}`;

const QUANT_HEAD_SHADER = /* wgsl */`
struct P { rows:u32, start:u32, bits:u32, _0:u32 };
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<u32>;
@group(0) @binding(2) var<storage,read> scales:array<u32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:P;
var<workgroup> sums:array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=g.x*8u+lane/8u;
    let part=lane%8u;
    var a=0.0;
    if (row<p.rows) {
        let perword=32u/p.bits;
        let mask=(1u<<p.bits)-1u;
        for (var gi=part;gi<48u;gi+=8u) {
            let si=row*48u+gi;
            let scale=bitcast<f32>(((scales[si/2u]>>((si%2u)*16u))&65535u)<<16u);
            var dot=0.0;
            for (var j=0u;j<32u;j++) {
                let i=row*1536u+gi*32u+j;
                let raw=(w[i/perword]>>((i%perword)*p.bits))&mask;
                let qvalue=i32(raw<<(32u-p.bits))>> (32u-p.bits);
                dot+=x[gi*32u+j]*f32(qvalue);
            }
            a+=dot*scale;
        }
    }
    sums[lane]=a;
    workgroupBarrier();
    for (var stride=4u;stride>0u;stride/=2u) {
        if (part<stride) { sums[lane]+=sums[lane+stride]; }
        workgroupBarrier();
    }
    if (part==0u && row<p.rows) { out[p.start+row]=30.0*tanh(clamp(sums[lane]/30.0,-10.0,10.0)); }
}`;


// Head uses signed two's complement; scales remain BF16 and activations FP32.
function vectorHeadShader(bits) {
    if (bits !== 8 && bits !== 4) throw new Error("Unsupported head bits");
    const words=bits===8?8:4;
    const unpack=bits===8?`return vec4<f32>(unpack4xI8(word));`:`
        let n=vec4<u32>(word,word>>4u,word>>8u,word>>12u)&vec4<u32>(15u);
        return vec4<f32>(vec4<i32>(n^vec4<u32>(8u))-vec4<i32>(8));`;
    return /* wgsl */`
struct P { rows:u32, start:u32, bits:u32, _0:u32 };
@group(0) @binding(0) var<storage,read> x:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> w:array<u32>;
@group(0) @binding(2) var<storage,read> scales:array<u32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> p:P;
fn decode4(word:u32)->vec4<f32> { ${unpack} }
var<workgroup> sums:array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=g.x*8u+lane/8u;
    let part=lane%8u;
    var a=0.0;
    if (row<p.rows) {
        for (var gi=part;gi<48u;gi+=8u) {
            let si=row*48u+gi;
            let scale=bitcast<f32>(((scales[si/2u]>>((si%2u)*16u))&65535u)<<16u);
            var sum=0.0;
            for (var j=0u;j<${words}u;j++) {
                let word=w[si*${words}u+j];
                ${bits===8?'sum+=dot(x[gi*8u+j],decode4(word));':'sum+=dot(x[gi*8u+j*2u],decode4(word))+dot(x[gi*8u+j*2u+1u],decode4(word>>16u));'}
            }
            a+=sum*scale;
        }
    }
    sums[lane]=a;
    workgroupBarrier();
    for (var stride=4u;stride>0u;stride/=2u) {
        if (part<stride) { sums[lane]+=sums[lane+stride]; }
        workgroupBarrier();
    }
    if (part==0u && row<p.rows) { out[p.start+row]=30.0*tanh(clamp(sums[lane]/30.0,-10.0,10.0)); }
}`;
}
const HEAD8_VECTOR_SHADER=vectorHeadShader(8);
const HEAD4_VECTOR_SHADER=vectorHeadShader(4);

function pipeline(device, code, label) {
    const module = device.createShaderModule({code, label});
    return device.createComputePipeline({
        label, layout: "auto", compute: {module, entryPoint: "main"}
    });
}

export async function validateShaders(device, log = () => {}) {
    const shaders = {head8Vector: HEAD8_VECTOR_SHADER, head4Vector: HEAD4_VECTOR_SHADER, w4Vector: W4_VECTOR_SHADER, w4PairVector: W4_PAIR_VECTOR_SHADER, w4GateVector: W4_GATE_VECTOR_SHADER, w4Pair: W4_PAIR_SHADER, w4Gate: W4_GATE_SHADER, w4: W4_SHADER, w4Tiled: W4_TILED_SHADER, argmaxFirst: ARGMAX_FIRST_SHADER, argmaxFinal: ARGMAX_FINAL_SHADER, rms: RMS_SHADER, rope: NORM_ROPE_SHADER,
        plemix: PLE_MIX_SHADER, add: ADD_SCALE_SHADER, scale: SCALE_SHADER,
        gelu: GELU_MUL_SHADER, geluple: GELU_PLE_SHADER, qk: QK_SHADER,
        softmax: SOFTMAX_SHADER, aout: ATTN_OUT_SHADER, head: BF16_HEAD_SHADER, online: ONLINE_ATTN_SHADER, quantHead: QUANT_HEAD_SHADER};
    for (const [name, code] of Object.entries(shaders)) {
        const module = device.createShaderModule({code, label: name});
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter(m => m.type === "error");
        if (errors.length) throw new Error(`${name}: ${errors.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
        await device.createComputePipelineAsync({label: name, layout: "auto", compute: {module, entryPoint: "main"}});
        log(`[shader PASS] ${name}`);
    }
}
// Opt-in pass-level GPU timing. One sample is one decode step.
const activeProfiles = new WeakMap();
const profileEncoders = new WeakMap();

export class GPUProfiler {
    constructor(device, capacity = 4096) {
        if (!device.features.has("timestamp-query")) {
            throw new Error("timestamp-query is not enabled");
        }
        this.device = device;
        this.capacity = capacity;
        this.records = [];
        this.querySet = device.createQuerySet({type: "timestamp", count: capacity});
        this.resolve = device.createBuffer({size: capacity * 8, usage: U.QUERY_RESOLVE | U.COPY_SRC});
        this.readback = device.createBuffer({size: capacity * 8, usage: U.COPY_DST | U.MAP_READ});
    }
    start() {
        if (activeProfiles.has(this.device)) throw new Error("Profiler already active");
        this.records = [];
        this.phase = null;
        this.position = null;
        activeProfiles.set(this.device, this);
    }
    stop() {
        if (activeProfiles.get(this.device) === this) activeProfiles.delete(this.device);
    }
    pass(encoder, group, label) {
        const index = this.records.length * 2;
        if (index + 1 >= this.capacity) throw new Error("Timestamp query capacity exceeded");
        this.records.push({group, label, phase: this.phase, position: this.position});
        return encoder.beginComputePass({timestampWrites: {
            querySet: this.querySet,
            beginningOfPassWriteIndex: index,
            endOfPassWriteIndex: index + 1,
        }});
    }
    async collect() {
        this.stop();
        const count = this.records.length * 2;
        if (!count) throw new Error("No GPU timestamps recorded");
        const encoder = this.device.createCommandEncoder();
        encoder.resolveQuerySet(this.querySet, 0, count, this.resolve, 0);
        encoder.copyBufferToBuffer(this.resolve, 0, this.readback, 0, count * 8);
        this.device.queue.submit([encoder.finish()]);
        await this.readback.mapAsync(GPUMapMode.READ);
        try {
            const ticks = new BigUint64Array(this.readback.getMappedRange(0, count * 8));
            return summarizeTimestamps(this.records, ticks);
        } finally {
            this.readback.unmap();
        }
    }
    dispose() {
        this.stop();
        this.querySet.destroy();
        this.resolve.destroy();
        this.readback.destroy();
    }
}

export function setProfilePhase(device, phase, position) {
    const profiler = activeProfiles.get(device);
    if (profiler) Object.assign(profiler, {phase, position});
}

export function summarizeTimestamps(records, ticks) {
    const groups = {}, kernels = {};
    let totalMs = 0, zeroPasses = 0;
    const forward = new Map();
    let inputPassMs = 0;
    for (let i = 0; i < records.length; i++) {
        const delta = ticks[2 * i + 1] - ticks[2 * i];
        if (delta < 0n) throw new Error("GPU timestamp order invalid");
        const ms = Number(delta) / 1e6;
        if (!ms) zeroPasses++;
        const {group, label} = records[i];
        groups[group] = (groups[group] ?? 0) + ms;
        kernels[label] = (kernels[label] ?? 0) + ms;
        totalMs += ms;
        if (records[i].phase === "input") inputPassMs += ms;
        if (records[i].phase === "forward") {
            const pos = records[i].position;
            const entry = forward.get(pos) ?? {position: pos, first: ticks[2 * i], last: ticks[2 * i + 1], passMs: 0};
            if (ticks[2 * i] < entry.first) entry.first = ticks[2 * i];
            if (ticks[2 * i + 1] > entry.last) entry.last = ticks[2 * i + 1];
            entry.passMs += ms;
            forward.set(pos, entry);
        }
    }
    const forwardBlocks = [...forward.values()].map(x => ({position: x.position, passMs: x.passMs, spanMs: Number(x.last - x.first) / 1e6}));
    const span = ticks[ticks.length - 1] - ticks[0];
    if (span < 0n) throw new Error("GPU timestamp span invalid");
    return {groups, kernels, totalMs, spanMs: Number(span) / 1e6, passes: records.length, zeroPasses, inputPassMs, forwardBlocks};
}

// Experimental, opt-in execution instrumentation. No changes to default dispatch.
const executionTests = new WeakMap();
export function setExecutionTest(device, state = null) {
    if (state) executionTests.set(device, state);
    else executionTests.delete(device);
}
export function newExecutionStats(passLimit = 0) {
    return {passLimit, encoders: 0, passes: 0, dispatches: 0, copies: 0,
        submissions: 0, fences: 0, encoderMs: 0, passBeginMs: 0,
        dispatchMs: 0, passEndMs: 0, copyMs: 0, finishMs: 0,
        submitMs: 0, fenceMs: 0, inputMs: 0, layerEncodeMs: 0,
        releaseMs: 0, blockWaitMs: 0};
}
function measured(stats, key, fn) {
    const t = performance.now();
    try { return fn(); }
    finally { stats[key] += performance.now() - t; }
}
export function submitProfileEncoder(device, encoder) {
    const stats = executionTests.get(device);
    if (!stats) { device.queue.submit([encoder.finish()]); return; }
    const command = measured(stats, "finishMs", () => encoder.finish());
    measured(stats, "submitMs", () => device.queue.submit([command]));
    stats.submissions++;
}
export function profileEncoder(device, group) {
    const stats = executionTests.get(device);
    const encoder = stats ? measured(stats, "encoderMs", () => device.createCommandEncoder()) : device.createCommandEncoder();
    const profiler = activeProfiles.get(device);
    if (!stats) {
        if (profiler) profileEncoders.set(encoder, {profiler, group});
        return encoder;
    }
    stats.encoders++;
    let pass = null, used = 0;
    function close() {
        if (!pass) return;
        measured(stats, "passEndMs", () => pass.end());
        pass = null;
        used = 0;
    }
    const wrapper = {
        copyBufferToBuffer(...args) {
            close();
            stats.copies++;
            measured(stats, "copyMs", () => encoder.copyBufferToBuffer(...args));
        },
        finish() { close(); return encoder.finish(); },
        run(pipe, bind, x, y, label) {
            const state = profileEncoders.get(wrapper);
            if (!pass) {
                pass = measured(stats, "passBeginMs", () => profiler
                    ? profiler.pass(encoder, state.group, stats.passLimit ? "grouped-dispatches" : label)
                    : encoder.beginComputePass());
                stats.passes++;
            }
            measured(stats, "dispatchMs", () => {
                pass.setPipeline(pipe);
                pass.setBindGroup(0, bind);
                pass.dispatchWorkgroups(x, y);
            });
            stats.dispatches++;
            used++;
            if (!stats.passLimit || used >= stats.passLimit) close();
        },
        close,
    };
    profileEncoders.set(wrapper, {profiler, group, wrapper});
    return wrapper;
}

export function profileGroup(encoder, group) {
    const state = profileEncoders.get(encoder);
    if (state) {
        // Keep timestamp group attribution valid; without profiling, group freely.
        if (state.profiler && state.group !== group) state.wrapper?.close();
        state.group = group;
    }
}

function dispatchGrid(encoder, pipe, bind, x, y = 1, label = pipe.label) {
    const state = profileEncoders.get(encoder);
    if (state?.wrapper) { state.wrapper.run(pipe, bind, x, y, label); return; }
    const pass = state?.profiler ? state.profiler.pass(encoder, state.group, label) : encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(x, y);
    pass.end();
}
function dispatch(encoder, pipe, bind, n, wg = 128) {
    dispatchGrid(encoder, pipe, bind, Math.ceil(n / wg));
}

export class GPUOps {
    constructor(device) {
        this.device=device;
        this.scratch = new ScratchPool(device);
        this.uniforms = new ImmutableUniformCache(device);
        this.bindings = new BindCache(device);
        this.fusionEnabled = true;
        this.vectorEnabled = true;
        this.prefillTileRows = 8;
        this.prefillPipelines = new Map();
        this.prefillVariants = new Map();
        this.prefillVariant = null;
        this.prefillGateEnabled = false;
        this.prefillGatePipeline = null;
        this.prefillGateDispatches = 0;
        this.fusedPairs = 0;
        this.fusedGates = 0;
        this.p={
            w4Vector:pipeline(device,W4_VECTOR_SHADER,"w4-vector"),
            w4PairVector:pipeline(device,W4_PAIR_VECTOR_SHADER,"w4-pair-vector"),
            w4GateVector:pipeline(device,W4_GATE_VECTOR_SHADER,"w4-gate-vector"),
            head8Vector:pipeline(device,HEAD8_VECTOR_SHADER,"head8-vector"),
            head4Vector:pipeline(device,HEAD4_VECTOR_SHADER,"head4-vector"),
            w4Pair:pipeline(device,W4_PAIR_SHADER,"w4-pair"),
            w4Gate:pipeline(device,W4_GATE_SHADER,"w4-gate"),
            w4Tiled:pipeline(device,W4_TILED_SHADER,"w4-tiled"),
            argmaxFirst:pipeline(device,ARGMAX_FIRST_SHADER,"argmax-first"),
            argmaxFinal:pipeline(device,ARGMAX_FINAL_SHADER,"argmax-final"),
            w4:pipeline(device,W4_SHADER,"w4a16"),
            rms:pipeline(device,RMS_SHADER,"rms"),
            add:pipeline(device,ADD_SCALE_SHADER,"add-scale"),
            scale:pipeline(device,SCALE_SHADER,"scale"),
            gelu:pipeline(device,GELU_MUL_SHADER,"gelu-mul"),
            geluple:pipeline(device,GELU_PLE_SHADER,"gelu-ple"),
            rope:pipeline(device,NORM_ROPE_SHADER,"norm-rope"),
            qk:pipeline(device,QK_SHADER,"qk"),
            softmax:pipeline(device,SOFTMAX_SHADER,"softmax"),
            aout:pipeline(device,ATTN_OUT_SHADER,"attention-out"),
            plemix:pipeline(device,PLE_MIX_SHADER,"ple-mix"),
            head:pipeline(device,BF16_HEAD_SHADER,"bf16-head"),
            online:pipeline(device,ONLINE_ATTN_SHADER,"online-attention"),
            quantHead:pipeline(device,QUANT_HEAD_SHADER,"quant-head"),
        };
        this.dummy=uploadF32(device,new Float32Array([1]),U.STORAGE,"dummy-scale");
    }
    params(garbage, bytes, fill) {
        if (!garbage) throw new Error("Uniform lifetime requires garbage list");
        const data=new ArrayBuffer(bytes);
        fill(new DataView(data));
        return this.uniforms.get(new Uint8Array(data),garbage);
    }
    uintParams(garbage, words) {
        if (!garbage) throw new Error("Uniform lifetime requires garbage list");
        return this.uniforms.get(new Uint8Array(words.buffer,words.byteOffset,words.byteLength),garbage);
    }
    canPair(a,b,rows) {
        return this.fusionEnabled && rows<8 && a.inDim===b.inDim && a.outDim===b.outDim && a.groupSize===b.groupSize && a.groups===b.groups;
    }
    pairedW4(encoder,a,b,x,rows,garbage,activate=false) {
        if(!this.canPair(a,b,rows)) throw new Error("Incompatible paired projections");
        const y=this.emptyF32(rows*a.outDim,activate?"fused-gelu":"paired-a");
        const z=activate?null:this.emptyF32(rows*a.outDim,"paired-b");
        const p=this.uintParams(garbage,new Uint32Array([rows,a.inDim,a.outDim,a.inDim/8,a.groups,a.groupSize,a.groupSize/8,rows*a.outDim]));
        const pipe=this.vectorEnabled ? (activate?this.p.w4GateVector:this.p.w4PairVector) : (activate?this.p.w4Gate:this.p.w4Pair);
        const buffers=[x,a.packed,a.scales,b.packed,b.scales,y];
        if(z) buffers.push(z);
        buffers.push(p);
        dispatchGrid(encoder,pipe,this.bindings.get(pipe,buffers),Math.ceil(a.outDim/16),rows);
        if(activate) this.fusedGates++; else this.fusedPairs++;
        return activate?y:[y,z];
    }
    optimizationSummary() {
        return {uniforms:this.uniforms.summary(),bindings:this.bindings.summary(),fusedPairs:this.fusedPairs,fusedGates:this.fusedGates};
    }
    emptyF32(n,label="") { return this.scratch.acquire(n*4,label); }
    release(buffer) {
        if (!this.scratch.release(buffer)) buffer.destroy();
    }
    releaseAll(buffers) {
        for (const buffer of new Set(buffers)) this.release(buffer);
    }
    encodeArgmax(encoder, logits, vocab, garbage) {
        profileGroup(encoder, "Argmax");
        const groups = Math.ceil(vocab / 256);
        const partial = this.emptyF32(groups * 4,"argmax-partial");
        const result = this.emptyF32(4,"argmax-result");
        dispatchGrid(encoder,this.p.argmaxFirst,this.bindings.get(this.p.argmaxFirst,[logits,partial]),groups);
        dispatchGrid(encoder,this.p.argmaxFinal,this.bindings.get(this.p.argmaxFinal,[partial,result]),1);
        garbage.push(partial);
        return result;
    }
    async preparePrefillTile(tileRows) {
        if (![8, 16, 32].includes(tileRows)) throw new Error("Invalid tile rows");
        if (tileRows === 8 || this.prefillPipelines.has(tileRows)) return;
        if (this.device.limits.maxComputeWorkgroupStorageSize < (tileRows * 64 + 1024) * 4) {
            throw new Error("Insufficient workgroup memory");
        }
        const label = `w4-tiled-${tileRows}`;
        const module = this.device.createShaderModule({code: makePrefillTileShader(tileRows), label});
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter(m => m.type === "error");
        if (errors.length) throw new Error(errors.map(m => m.message).join("; "));
        const pipe = await this.device.createComputePipelineAsync({label, layout: "auto", compute: {module, entryPoint: "main"}});
        this.prefillPipelines.set(tileRows, pipe);
    }
    async preparePrefillVariant(name) {
        if (this.prefillVariants.has(name)) return;
        const config = PREFILL_VARIANTS[name];
        if (!config) throw new Error("Unknown prefill variant");
        if ((16 + 2 * config.n) * config.k * 4 > this.device.limits.maxComputeWorkgroupStorageSize) {
            throw new Error("Insufficient workgroup memory");
        }
        const pipes = {};
        for (const fused of [false, true]) {
            const label = `w4-tiled-${name}${fused ? "-gate" : ""}`;
            const module = this.device.createShaderModule({code: makePrefillVariantShader(config, fused), label});
            const info = await module.getCompilationInfo();
            const errors = info.messages.filter(m => m.type === "error");
            if (errors.length) throw new Error(errors.map(m => m.message).join("; "));
            pipes[fused ? "gate" : "linear"] = await this.device.createComputePipelineAsync({
                label, layout: "auto", compute: {module, entryPoint: "main"}
            });
        }
        this.prefillVariants.set(name, {config, ...pipes});
    }
    setPrefillVariant(name = null) {
        if (name !== null && !this.prefillVariants.has(name)) throw new Error("Prepare variant first");
        this.prefillVariant = name === null ? null : this.prefillVariants.get(name);
    }
    async preparePrefillGate() {
        if (this.prefillGatePipeline) return;
        if (this.device.limits.maxComputeWorkgroupStorageSize < 12288) {
            throw new Error("Insufficient workgroup memory for fused Gate/Up");
        }
        const label = "w4-tiled-gate-16";
        const module = this.device.createShaderModule({code: W4_TILED_GATE16_SHADER, label});
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter(m => m.type === "error");
        if (errors.length) throw new Error(errors.map(m => m.message).join("; "));
        this.prefillGatePipeline = await this.device.createComputePipelineAsync({
            label, layout: "auto", compute: {module, entryPoint: "main"}
        });
    }
    setPrefillGate(enabled) {
        if (enabled && !this.prefillGatePipeline) throw new Error("Prepare fused Gate/Up first");
        this.prefillGateEnabled = Boolean(enabled);
    }
    canPrefillGate(a, b, rows) {
        return this.prefillGateEnabled && this.prefillGatePipeline &&
            this.prefillTileRows === 16 && rows >= 16 &&
            a.inDim === b.inDim && a.outDim === b.outDim &&
            a.groupSize === b.groupSize && a.groups === b.groups;
    }
    prefillGate(encoder, a, b, x, rows, garbage) {
        if (!this.canPrefillGate(a, b, rows)) throw new Error("Incompatible fused Gate/Up");
        const y = this.emptyF32(rows * a.outDim, "prefill-fused-gelu");
        const p = this.uintParams(garbage, new Uint32Array([
            rows, a.inDim, a.outDim, a.inDim / 8, a.groups, a.groupSize,
            a.groupSize / 8, rows * a.outDim
        ]));
        const variant = this.prefillVariant;
        const pipe = variant?.gate ?? this.prefillGatePipeline;
        const buffers = [x, a.packed, a.scales, b.packed, b.scales, y, p];
        dispatchGrid(encoder, pipe, this.bindings.get(pipe, buffers), Math.ceil(a.outDim / (variant?.config.n ?? 16)), Math.ceil(rows / 16));
        this.prefillGateDispatches++;
        return y;
    }
    setPrefillTile(tileRows) {
        if (tileRows !== 8 && !this.prefillPipelines.has(tileRows)) throw new Error("Prepare tile first");
        this.prefillTileRows = tileRows;
    }
    w4(encoder, linear, x, rows, garbage=null) {
        const y=this.emptyF32(rows*linear.outDim,`${linear.name}:out`);
        const p=this.params(garbage,32,d=>{
            const vals=[rows,linear.inDim,linear.outDim,linear.inDim/8,linear.groups,linear.groupSize,linear.groupSize/8,rows*linear.outDim];
            vals.forEach((v,i)=>d.setUint32(i*4,v,true));
        });
        const tiled = rows >= 8;
        const tileRows = this.prefillTileRows;
        const variant = tiled && tileRows === 16 ? this.prefillVariant : null;
        const pipe = tiled
            ? (variant?.linear ?? (tileRows === 8 ? this.p.w4Tiled : this.prefillPipelines.get(tileRows)))
            : (this.vectorEnabled ? this.p.w4Vector : this.p.w4);
        dispatchGrid(encoder,pipe,this.bindings.get(pipe,[x,linear.packed,linear.scales,y,p]),Math.ceil(linear.outDim/(variant?.config.n ?? 16)),tiled ? Math.ceil(rows/tileRows) : rows);
        return y;
    }
    rms(encoder,x,rows,width,scale=null,garbage=null) {
        const y=this.emptyF32(rows*width,"rms-out");
        const p=this.params(garbage,32,d=>{
            d.setUint32(0,rows,true);d.setUint32(4,width,true);d.setUint32(8,scale?1:0,true);d.setFloat32(16,1e-6,true);
        });
        dispatchGrid(encoder,this.p.rms,this.bindings.get(this.p.rms,[x,scale??this.dummy,y,p]),rows);
        return y;
    }
    addScale(encoder,a,b,n,scale=1,garbage=null) {
        const y=this.emptyF32(n,"add-out");const p=this.params(garbage,32,d=>{d.setUint32(0,n,true);d.setFloat32(16,scale,true);});
        dispatch(encoder,this.p.add,this.bindings.get(this.p.add,[a,b,y,p]),n,256);return y;
    }
    scale(encoder,a,n,s,garbage=null) {
        const y=this.emptyF32(n,"scale-out");const p=this.params(garbage,32,d=>{d.setUint32(0,n,true);d.setFloat32(16,s,true);});
        dispatch(encoder,this.p.scale,this.bindings.get(this.p.scale,[a,y,p]),n,256);return y;
    }
    geluMul(encoder,gate,up,n,garbage=null) {
        const y=this.emptyF32(n,"gelu-mul");const p=this.uintParams(garbage,new Uint32Array([n,0,0,0]));
        dispatch(encoder,this.p.gelu,this.bindings.get(this.p.gelu,[gate,up,y,p]),n,256);return y;
    }
    geluPle(encoder,gate,ple,rows,layer,garbage=null) {
        const n=rows*256,y=this.emptyF32(n,"gelu-ple");const p=this.uintParams(garbage,new Uint32Array([rows,layer,256,n]));
        dispatch(encoder,this.p.geluple,this.bindings.get(this.p.geluple,[gate,ple,y,p]),n,256);return y;
    }
    normRope(encoder,x,rows,heads,hd,pos0,scale,ropeProp,base,garbage=null) {
        const n=rows*heads*hd,y=this.emptyF32(n,"rope-out");
        const p=this.params(garbage,48,d=>{
            [rows,heads,hd,pos0,Math.floor(ropeProp*hd/2),n,0,0].forEach((v,i)=>d.setUint32(i*4,v,true));
            d.setFloat32(32,1e-6,true);d.setFloat32(36,base,true);
        });
        dispatchGrid(encoder,this.p.rope,this.bindings.get(this.p.rope,[x,scale,y,p]),rows*heads);return y;
    }
    attention(encoder,q,kcache,vcache,qrows,heads,hd,keylen,qpos0,sliding,window,garbage=null) {
        const capacity = kcache.size / (hd * 4);
        if (keylen !== qpos0 + qrows || capacity < Math.min(keylen, sliding ? window + qrows - 1 : keylen)) {
            throw new Error("Invalid attention cache range");
        }
        const out = this.emptyF32(qrows * heads * hd, "online-attn-out");
        const p = this.uintParams(garbage, new Uint32Array([heads, hd, qpos0, window, capacity, sliding ? 1 : 0, 0, 0]));
        dispatchGrid(encoder, this.p.online, this.bindings.get(this.p.online, [q,kcache,vcache,out,p]), qrows, heads);
        
        return out;
    }
    quantHeadChunk(encoder,x,chunk,out,bits,garbage) {
        const p = this.uintParams(garbage,new Uint32Array([chunk.rows,chunk.start,bits,0]));
        if (bits!==8 && bits!==4) throw new Error("Unsupported head bits");
        const pipe=this.vectorEnabled ? (bits===8?this.p.head8Vector:this.p.head4Vector) : this.p.quantHead;
        dispatchGrid(encoder,pipe,this.bindings.get(pipe,[x,chunk.packed,chunk.scales,out,p]),Math.ceil(chunk.rows/8));
        
    }
    pleMix(encoder,proj,normScale,tokenPle,rows,garbage=null) {
        const n=rows*35*256,y=this.emptyF32(n,"ple-mix");const p=this.params(garbage,32,d=>{d.setUint32(0,n,true);d.setFloat32(16,1,true);});
        dispatchGrid(encoder,this.p.plemix,this.bindings.get(this.p.plemix,[proj,normScale,tokenPle,y,p]),rows*35);return y;
    }
    headChunk(encoder,x,weightChunk,out,outOffset,rows,garbage=null) {
        const p=this.params(garbage,32,d=>{
            d.setUint32(0,1536,true);d.setUint32(4,rows,true);d.setUint32(8,outOffset,true);d.setUint32(12,rows,true);
            d.setFloat32(16,1,true);d.setFloat32(20,30,true);
        });
        dispatch(encoder,this.p.head,this.bindings.get(this.p.head,[x,weightChunk,out,p]),rows);
    }
    dispose(){this.bindings.clear();this.uniforms.dispose();this.scratch.dispose();this.dummy.destroy();}
}

export class GPUW4Linear {
    constructor(device,name,inDim,outDim,groupSize,packed,scales) {
        Object.assign(this,{device,name,inDim,outDim,groupSize,packed,scales});
        this.groups=inDim/groupSize;
    }
    static async load(device,reader,base) {
        const pi=reader.info(`${base}.weight_packed`), si=reader.info(`${base}.weight_scale`);
        const outDim=pi.shape[0],inDim=pi.shape[1]*8, groups=si.shape[1],groupSize=inDim/groups;
        const [pb,sb]=await Promise.all([reader.bytes(`${base}.weight_packed`),reader.bytes(`${base}.weight_scale`)]);
        return new GPUW4Linear(device,base,inDim,outDim,groupSize,
            uploadBytes(device,new Uint8Array(pb),U.STORAGE,`${base}:packed`),
            uploadBytes(device,new Uint8Array(sb),U.STORAGE,`${base}:scales`));
    }
    dispose(){this.packed.destroy();this.scales.destroy();}
}

export function topK(logits,k=10) {
    const a=[];

    for(let i=0;i<logits.length;i++) {
        const value=logits[i];

        if(!Number.isFinite(value)) {
            continue;
        }

        if(a.length<k || value>a[a.length-1].value) {
            a.push({
                tokenId:i,
                value
            });

            a.sort((x,y)=> y.value-x.value);

            if(a.length>k) {
                a.pop();
            }
        }
    }

    if(a.length===0) {
        throw new Error("topK(): no finite logits.");
    }

    return a;
}
