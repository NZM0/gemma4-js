import { groupRows, settleReads } from "./parameter-io.js";

// Local Blob/File adapter. No whole-model ArrayBuffer or persistent CPU cache.
export class TurboHeadReader {
    constructor(manifest, files, bits = 8) {
        if (manifest.format !== 'gemma4-turbo-head-v1') {
            throw new Error('Unsupported head manifest');
        }
        this.bits = bits;
        this.width = manifest.shape[1];
        this.vocab = manifest.shape[0];
        this.chunks = manifest.modes[String(bits)].chunks;
        this.files = files;
        if (![4,8].includes(bits) || this.width!==1536 || this.vocab!==262144 || manifest.group_size!==32 || manifest.scale_dtype!=="BF16_LE") throw new Error("Invalid head format");
        let start=0;
        for(const c of this.chunks) {
            if(c.start!==start || !Number.isInteger(c.rows) || c.rows<=0 || c.packed_bytes!==c.rows*1536*bits/8 || c.scales_bytes!==c.rows*96) throw new Error("Invalid head chunk layout");
            for(const key of ["packed","scales"]) if(files.get(c[key])?.size!==c[key+"_bytes"]) throw new Error("Missing/invalid "+c[key]);
            start+=c.rows;
        }
        if(start!==this.vocab) throw new Error("Incomplete head");
    }

    async embeddingRows(ids) {
        const out = new Float32Array(ids.length * this.width);
        const scratch = new DataView(new ArrayBuffer(4));
        const stride = this.width * this.bits / 8;
        for (const [id, positions] of groupRows(ids)) {
            const c = this.chunks.find(c => id >= c.start && id < c.start + c.rows);
            if (!c) throw new Error("Invalid token id " + id);
            const row = id - c.start;
            const [packed, scales] = await settleReads([
                Promise.resolve().then(() => this.files.get(c.packed).slice(row * stride, (row + 1) * stride).arrayBuffer()),
                Promise.resolve().then(() => this.files.get(c.scales).slice(row * 96, (row + 1) * 96).arrayBuffer())
            ]);
            if (packed.byteLength !== stride || scales.byteLength !== 96) {
                throw new Error(`Truncated INT${this.bits} embedding row: token ${id}`);
            }
            const bytes = new Uint8Array(packed);
            const dv = new DataView(scales);
            const offset = positions[0] * this.width;
            for (let g = 0; g < 48; g++) {
                scratch.setUint32(0, dv.getUint16(g * 2, true) << 16, true);
                const scale = scratch.getFloat32(0, true);
                for (let j = 0; j < 32; j++) {
                    const i = g * 32 + j;
                    const q = this.bits === 8 ? bytes[i] : (bytes[i >> 1] >> ((i & 1) * 4)) & 15;
                    const sign = 1 << (this.bits - 1);
                    out[offset + i] = (q >= sign ? q - 2 * sign : q) * scale;
                }
            }
            for (let j = 1; j < positions.length; j++) {
                out.copyWithin(positions[j] * this.width, offset, offset + this.width);
            }
        }
        return out;
    }
    async *uploadChunks(device) {
        for (const chunk of this.chunks) {
            const buffers = [];
            try {
                for (const key of ['packed', 'scales']) {
                    const file = this.files.get(chunk[key]);
                    const size = chunk[key + '_bytes'];
                    if (!file || file.size !== size || size % 4) {
                        throw new Error('Invalid chunk: ' + chunk[key]);
                    }
                    if (size > device.limits.maxStorageBufferBindingSize || size > device.limits.maxBufferSize) {
                        throw new Error('Chunk exceeds device limit');
                    }
                    const buffer = device.createBuffer({
                        size,
                        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                        label: chunk[key],
                    });
                    buffers.push(buffer);
                    for (let offset = 0; offset < size; offset += 4 * 1024 * 1024) {
                        const data = await file.slice(offset, Math.min(size, offset + 4 * 1024 * 1024)).arrayBuffer();
                        device.queue.writeBuffer(buffer, offset, data);
                        await device.queue.onSubmittedWorkDone();
                    }
                }
            } catch (error) {
                for (const buffer of buffers) buffer.destroy();
                throw error;
            }
            // Ownership transfers to caller; caller must destroy on unload/failure.
            yield { start: chunk.start, rows: chunk.rows, packed: buffers[0], scales: buffers[1] };
        }
    }
}

export const TURBO_BUILD = "turbo-1.0.0";
