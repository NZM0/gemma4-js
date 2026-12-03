
import {
    GPUOps,
    profileEncoder,
    profileGroup,
    submitProfileEncoder,
    setExecutionTest,
    newExecutionStats,
    setProfilePhase,
    GPUW4Linear,
    SafeFileReader,
    uploadF32,
    createBuffer,
    readF32,
    topK,
    decodeArgmax,
} from "./gpu-runtime.js?v=turbo-prefill-v2";

import { InferenceStates, commonPrefixLength } from "./inference-state.js?v=cache-state-b1";
export { CacheBudgetError } from "./inference-state.js?v=cache-state-b1";

const U=GPUBufferUsage;
const HIDDEN=1536, PLE=256, LAYERS=35, HEADS=8, MAX_SEQ_DEFAULT=512;

function finiteStats(a) {
    let finite = 0;
    let nan = 0;
    let inf = 0;
    let min = Infinity;
    let max = -Infinity;
    let sum = 0;
    let sumSq = 0;

    for (let i = 0; i < a.length; i++) {
        const v = a[i];

        if (Number.isNaN(v)) {
            nan++;
            continue;
        }

        if (!Number.isFinite(v)) {
            inf++;
            continue;
        }

        finite++;
        min = Math.min(min, v);
        max = Math.max(max, v);
        sum += v;
        sumSq += v * v;
    }

    const mean = finite > 0 ? sum / finite : NaN;
    const variance = finite > 0 ? Math.max(0, sumSq / finite - mean * mean) : NaN;

    return {
        count: a.length,
        finite,
        nan,
        inf,
        min: finite > 0 ? min : NaN,
        max: finite > 0 ? max : NaN,
        mean,
        std: Number.isFinite(variance) ? Math.sqrt(variance) : NaN,
    };
}

function formatStats(s) {
    return (
        `finite=${s.finite}/${s.count} ` + `nan=${s.nan} inf=${s.inf} ` + `min=${Number(s.min).toExponential(3)} ` + `max=${Number(s.max).toExponential(3)} ` + `mean=${Number(s.mean).toExponential(3)} ` + `std=${Number(s.std).toExponential(3)}`
    );
}

function spec(i) {
    const full=(i+1)%5===0;
    return {
        full,
        headDim:full?512:256,
        intermediate:i<15?6144:12288,
        shared:i>=15,
        storeShared:i===13||i===14,
        attentionType:full?"full":"sliding",
        ropeBase:full?1_000_000:10_000,
        ropeProp:full?0.25:1.0,
    };
}

function linearsForLayer(i) {
    const root=`model.language_model.layers.${i}`, s=spec(i);
    const names={
        q:`${root}.self_attn.q_proj`,
        o:`${root}.self_attn.o_proj`,
        gate:`${root}.mlp.gate_proj`,
        up:`${root}.mlp.up_proj`,
        down:`${root}.mlp.down_proj`,
        pleGate:`${root}.per_layer_input_gate`,
        pleProj:`${root}.per_layer_projection`,
    };
    if(!s.shared) {
        names.k=`${root}.self_attn.k_proj`;
        names.v=`${root}.self_attn.v_proj`;
    }
    return names;
}

async function loadScale(device,reader,name,label=name) {
    const x=await reader.bf16(name);
    return uploadF32(device,x,U.STORAGE,label);
}

async function loadLayer(device,reader,i,progress) {
    const root=`model.language_model.layers.${i}`, s=spec(i);
    const names=linearsForLayer(i), linear={};
    for(const [key,base] of Object.entries(names)) {
        linear[key]=await GPUW4Linear.load(device,reader,base);
        progress?.(`  ${base}`);
    }
    const norm={
        input:await loadScale(device,reader,`${root}.input_layernorm.weight`),
        postAttn:await loadScale(device,reader,`${root}.post_attention_layernorm.weight`),
        preFfw:await loadScale(device,reader,`${root}.pre_feedforward_layernorm.weight`),
        postFfw:await loadScale(device,reader,`${root}.post_feedforward_layernorm.weight`),
        postPle:await loadScale(device,reader,`${root}.post_per_layer_input_norm.weight`),
        q:await loadScale(device,reader,`${root}.self_attn.q_norm.weight`),
        k:s.shared?null:await loadScale(device,reader,`${root}.self_attn.k_norm.weight`),
    };
    const skipScale=await reader.scalarBF16(`${root}.layer_scalar`);
    return {i,s,linear,norm,skipScale};
}

// Local ring retains the oldest key needed by a whole prefill block.
const PREFILL_BLOCK = 128;
class KVCache {
    constructor(device, headDim, maxSeq, label, sliding, capacity = null) {
        Object.assign(this, {device, headDim, maxSeq, label, sliding, length: 0, oldest: 0});
        this.initialCapacity = Math.min(maxSeq, sliding ? 512 + PREFILL_BLOCK - 1 : 512);
        this.capacity = capacity ?? this.initialCapacity;
        this.k = this.allocate(this.capacity, "k");
        try {
            this.v = this.allocate(this.capacity, "v");
        } catch (error) {
            this.k.destroy();
            throw error;
        }
    }
    reset() {
        this.length = 0;
        this.oldest = 0;
    }
    canRewind(position) {
        if (!Number.isInteger(position) || position < 0 || position > this.length) return false;
        // Keep the entire preceding sliding window. Zero is a fresh reset.
        return position === 0 || !this.sliding || Math.max(0, position - 512) >= this.oldest;
    }
    rewind(position) {
        if (!this.canRewind(position)) throw new Error("KV rewind would access overwritten rows");
        if (position === 0) this.reset();
        else this.length = position;
        // Do not decrease oldest on a nonzero rewind: overwritten rows stay lost.
    }
    emptyClone() {
        return new KVCache(this.device, this.headDim, this.maxSeq, this.label + ":copy", this.sliding, this.capacity);
    }
    copyTo(encoder, target) {
        if (target.device !== this.device || target.headDim !== this.headDim || target.capacity !== this.capacity || target.length !== 0 || target.sliding !== this.sliding) {
            throw new Error("Incompatible KV copy target");
        }
        const stride = this.headDim * 4;
        const count = this.length - this.oldest;
        const offset = this.oldest % this.capacity;
        const first = Math.min(count, this.capacity - offset);
        for (const [source, destination] of [[this.k, target.k], [this.v, target.v]]) {
            if (first) encoder.copyBufferToBuffer(source, offset * stride, destination, offset * stride, first * stride);
            if (first < count) encoder.copyBufferToBuffer(source, 0, destination, 0, (count - first) * stride);
        }
        target.length = this.length;
        target.oldest = this.oldest;
        return count * stride * 2;
    }
    allocate(capacity,suffix) {
        return createBuffer(this.device,capacity*this.headDim*4,U.STORAGE|U.COPY_DST|U.COPY_SRC,`${this.label}:${suffix}`);
    }
    append(encoder,kNew,vNew,rows,startPos,garbage) {
        if(startPos!==this.length || startPos+rows>this.maxSeq || rows>PREFILL_BLOCK) throw new Error("Invalid KV append");
        if (!this.sliding && startPos+rows>this.capacity) {
            const capacity=Math.min(this.maxSeq,Math.max(this.capacity*2,startPos+rows));
            const k = this.allocate(capacity, "k");
            let v;
            try {
                v = this.allocate(capacity, "v");
                if (startPos) {
                    encoder.copyBufferToBuffer(this.k, 0, k, 0, startPos * this.headDim * 4);
                    encoder.copyBufferToBuffer(this.v, 0, v, 0, startPos * this.headDim * 4);
                }
            } catch (error) {
                k.destroy();
                v?.destroy();
                throw error;
            }
            garbage.push(this.k,this.v);
            Object.assign(this,{k,v,capacity});
        }
        const stride=this.headDim*4;
        const offset=startPos%this.capacity;
        const first=Math.min(rows,this.capacity-offset);
        for(const [src,dst] of [[kNew,this.k],[vNew,this.v]]) {
            encoder.copyBufferToBuffer(src,0,dst,offset*stride,first*stride);
            if(first<rows) encoder.copyBufferToBuffer(src,first*stride,dst,0,(rows-first)*stride);
        }
        this.length+=rows;
        if (this.sliding) this.oldest = Math.max(this.oldest, this.length - this.capacity);
    }
    dispose(){this.k.destroy();this.v.destroy();}
}

export class Gemma4WebGPU {
    constructor(device,reader,{maxSeq=MAX_SEQ_DEFAULT,lmChunkRows=4096,headReader=null,log=()=>{}}={}) {
        Object.assign(this,{device,reader,maxSeq,lmChunkRows,headReader,log});
        if (!Number.isInteger(maxSeq) || maxSeq<1 || maxSeq>4096) throw new Error("maxSeq must be 1..4096");
        this.ops=new GPUOps(device);
        this.layers=[];
        this._states = new InferenceStates(this, layer => new KVCache(
            this.device, layer.s.headDim, this.maxSeq, `layer${layer.i}`, !layer.s.full
        ));
        this._busy = false;
        this._disposed = false;
        this._deviceLost = null;
        device.lost?.then(info => { this._deviceLost = info; });
        this.lmChunks=[];
        this.loaded=false;
        this.prefillBlockSize = PREFILL_BLOCK;
        this.prefillFenceEvery = 0;
        this.prefillPassLimit = 0;
    }

    get caches() { return this._states.active.caches; }
    get shared() { return this._states.active.shared; }
    get activeState() { return this._states.activeHandle; }
    get defaultState() { return this._states.defaultHandle; }

    _assertIdle() {
        if (this._disposed) throw new Error("Model disposed");
        if (this._busy) throw new Error("Inference engine busy; await the previous operation");
        if (this._deviceLost) throw new Error("GPU device lost; reload the model");
    }

    async _exclusive(operation) {
        this._assertIdle();
        this._busy = true;
        try {
            return await operation();
        } finally {
            this._busy = false;
        }
    }

    _assertLoaded() {
        if (!this.loaded) throw new Error("Model not loaded.");
    }

    async load() {
        return this._exclusive(async () => {
            if (this.loaded || this.layers.length) throw new Error("Model already loaded or partially loaded; dispose before retry");
            return this._load();
        });
    }

    async _load() {
        this.log("Loading top-level W4A16 projection...");
        this.topProj=await GPUW4Linear.load(
            this.device,this.reader,"model.language_model.per_layer_model_projection"
        );
        this.pleNorm=await loadScale(this.device,this.reader,"model.language_model.per_layer_projection_norm.weight");
        this.finalNorm=await loadScale(this.device,this.reader,"model.language_model.norm.weight");

        this.log("Loading 35 quantized transformer layers...");
        for(let i=0;i<LAYERS;i++) {
            this.log(`Layer ${String(i).padStart(2,"0")} ${spec(i).full?"GLOBAL":"local"}...`);
            const layer=await loadLayer(this.device,this.reader,i);
            this.layers.push(layer);
            if(!layer.s.shared) {
                this.caches[i]=new KVCache(this.device,layer.s.headDim,this.maxSeq,`layer${i}`,!layer.s.full);
            } else {
                this.caches[i]=null;
            }
        }

        if (this.headReader) {
            this.vocab=this.headReader.vocab;
            this.log(`Loading tied INT${this.headReader.bits} head...`);
            for await (const chunk of this.headReader.uploadChunks(this.device)) this.lmChunks.push(chunk);
            this.loaded=true;
            this.log("GPU model preload complete.");
            return;
        }
        this.log("Loading tied BF16 LM-head embedding in GPU chunks...");
        const info=this.reader.info("model.language_model.embed_tokens.weight");
        const vocab=info.shape[0], width=info.shape[1];
        this.vocab=vocab;
        const rowBytes=width*2;
        for(let start=0;start<vocab;start+=this.lmChunkRows) {
            const rows=Math.min(this.lmChunkRows,vocab-start);
            const ab=await this.reader.rangeInTensor(
                "model.language_model.embed_tokens.weight",start*rowBytes,rows*rowBytes
            );
            const buffer=this.device.createBuffer({
                size:Math.max(4,(ab.byteLength+3)&~3),
                usage:U.STORAGE|U.COPY_DST,
                label:`lm-head:${start}`,
            });
            this.device.queue.writeBuffer(buffer,0,ab);
            this.lmChunks.push({start,rows,buffer});
            if(start%(this.lmChunkRows*8)===0) this.log(`  vocab ${start}..${start+rows-1}`);
        }
        this.loaded=true;
        this.log("GPU model preload complete.");
    }

    resetCache() {
        this._assertIdle();
        this._resetActiveCache();
    }

    _resetActiveCache() {
        this._states.reset();
        this.ops.bindings.clear();
        this.ops.scratch.trim();
    }

    async createState() {
        return this._exclusive(() => {
            this._assertLoaded();
            return this._states.create();
        });
    }

    async activateState(state) {
        return this._exclusive(async () => {
            this._assertLoaded();
            const start = performance.now();
            await this._states.activate(state);
            return {state, elapsedMs: performance.now() - start};
        });
    }

    async cloneState(state = this.activeState) {
        return this._exclusive(() => {
            this._assertLoaded();
            return this._states.clone(state);
        });
    }

    async saveCache(state = this.activeState) {
        return this._exclusive(() => {
            this._assertLoaded();
            return this._states.save(state);
        });
    }

    async restoreCache(snapshot, {state = this.activeState} = {}) {
        return this._exclusive(() => {
            this._assertLoaded();
            return this._states.restore(snapshot, state);
        });
    }

    async releaseCache(handle) {
        return this._exclusive(() => this._states.release(handle));
    }

    async releaseState(state) {
        if (state?.kind !== "state") throw new Error("Expected state handle");
        return this.releaseCache(state);
    }

    stateInfo(handle = this.activeState) {
        this._assertIdle();
        return this._states.info(handle);
    }

    stateSummary() {
        this._assertIdle();
        return this._states.summary();
    }

    setCacheBudget(bytes = Infinity) {
        this._assertIdle();
        this._assertLoaded();
        this._states.setBudget(bytes);
    }

    canRewindCache(position) {
        this._assertIdle();
        this._assertLoaded();
        return this._states.canRewind(position);
    }

    async rewindCache(position) {
        return this._exclusive(async () => {
            this._assertLoaded();
            const start = performance.now();
            if (!this._states.canRewind(position)) throw new Error("Cannot rewind: required KV has been overwritten or state is invalid");
            await this.device.queue.onSubmittedWorkDone();
            this._states.rewind(position);
            return {position, elapsedMs: performance.now() - start};
        });
    }

    _cacheSignature(diagnostic) {
        const ops = this.ops;
        return JSON.stringify({
            block: this.prefillBlockSize,
            rows: ops.prefillTileRows,
            variant: ops.prefillVariant?.config ?? null,
            gate: ops.prefillGateEnabled,
            fusion: ops.fusionEnabled,
            vector: ops.vectorEnabled,
            diagnostic: Boolean(diagnostic)
        });
    }

    _validateForward(tokenIds, startPos) {
        this._assertLoaded();
        const state = this._states.active;
        this._states.assertValid(state);
        if (!Number.isInteger(startPos) || startPos !== state.tokens.length || !tokenIds.length ||
            startPos + tokenIds.length > this.maxSeq || !Array.from(tokenIds).every(id => Number.isInteger(id) && id >= 0 && id < this.vocab)) {
            throw new Error("Invalid forward range or token IDs");
        }
    }

    async _prepareCachedRange(tokenIds, state, diagnostic, needsLogits) {
        this._assertLoaded();
        const ids = Array.from(tokenIds);
        if (!ids.length || ids.length > this.maxSeq || ids.some(id => !Number.isInteger(id) || id < 0 || id >= this.vocab)) {
            throw new Error("Invalid cached prefill input");
        }
        const previous = this._states.get(this._states.states, state);
        const matchStart = performance.now();
        const matched = commonPrefixLength(previous.tokens, ids);
        const matchMs = performance.now() - matchStart;
        const switchStart = performance.now();
        await this._states.activate(state);
        const switchMs = performance.now() - switchStart;
        let reused = Math.min(matched, ids.length - (needsLogits ? 1 : 0));
        let fallback = null;
        if (!this._states.isValid(previous)) fallback = "invalid-state";
        else if (previous.tokens.length && previous.signature !== this._cacheSignature(diagnostic)) fallback = "profile-changed";
        else if (reused && !this._states.canRewind(reused)) fallback = "ring-overwritten";
        else if (!reused) fallback = "no-reusable-prefix";
        const rewindStart = performance.now();
        if (fallback) {
            reused = 0;
            this._resetActiveCache();
        } else if (reused !== previous.tokens.length) {
            await this.device.queue.onSubmittedWorkDone();
            this._states.rewind(reused);
        }
        const rewindMs = performance.now() - rewindStart;
        return {ids, metrics: {matched, reused, computed: ids.length - reused, fallback, matchMs, switchMs, rewindMs}};
    }

    // Materialize a reusable prefix without running the LM head. Full hits need
    // no additional transformer work. The caller supplies actual token IDs.
    async preparePrefix(tokenIds, {state = this.activeState, diagnostic = false} = {}) {
        return this._exclusive(async () => {
            const start = performance.now();
            const {ids, metrics} = await this._prepareCachedRange(tokenIds, state, diagnostic, false);
            const forwardStart = performance.now();
            let hidden;
            try {
                if (metrics.computed) hidden = await this._forward(ids.slice(metrics.reused), metrics.reused, {diagnostic});
                await this.device.queue.onSubmittedWorkDone();
            } finally {
                hidden?.destroy();
            }
            return {...metrics, forwardMs: performance.now() - forwardStart, totalMs: performance.now() - start};
        });
    }

    // Full rendered/tokenized prompt, not a textual substring. An identical prompt
    // recomputes its final token so the existing LM-head path needs no saved hidden state.
    async prefillWithCache(tokenIds, {state = this.activeState, diagnostic = false, compact = false} = {}) {
        return this._exclusive(async () => {
            const start = performance.now();
            const {ids, metrics} = await this._prepareCachedRange(tokenIds, state, diagnostic, true);
            const forwardStart = performance.now();
            const result = await this._greedy(ids.slice(metrics.reused), metrics.reused, {diagnostic, compact});
            const forwardAndHeadMs = performance.now() - forwardStart;
            return {...result, cache: {...metrics, forwardAndHeadMs, totalMs: performance.now() - start}};
        });
    }

    async inputBuffers(tokenIds) {
        const embedPromise = this.headReader ? this.headReader.embeddingRows(tokenIds) : this.reader.bf16Rows("model.language_model.embed_tokens.weight", tokenIds);

        const pleGpuPromise = (typeof this.reader.pleRowsToGpu === "function")
            ? this.reader.pleRowsToGpu(this.device,tokenIds)
            : this.reader
                .bf16Rows("model.language_model.embed_tokens_per_layer.weight", tokenIds)
                .then(ple => uploadF32(this.device, ple, U.STORAGE, "token-ple"));

        const [embed,ple] = await Promise.all([embedPromise, pleGpuPromise]);

        return {
            embed:uploadF32(this.device,embed,U.STORAGE,"token-embed"),
            ple,
        };
    }

    encodeLayer(encoder,layer,hidden,perLayer,rows,startPos,garbage,probes=null) {
        const {ops}=this, {s,linear,norm}=layer;
        const nHidden=rows*HIDDEN;
        const trash=(x)=>{ if(x) garbage.push(x); return x; };
        const probe=(name,buffer,count)=>{
            if(probes)probes.push({name,buffer,count});
            return buffer;
        };

        const pre=probe("preAttention", ops.rms(encoder,hidden,rows,HIDDEN,norm.input,garbage), rows*HIDDEN);
        const qRaw=probe("qRaw", ops.w4(encoder,linear.q,pre,rows,garbage), rows*HEADS*s.headDim);
        const q=probe(
            "qNormRoPE",
            ops.normRope(encoder,qRaw,rows,HEADS,s.headDim,startPos,norm.q,s.ropeProp,s.ropeBase,garbage),
            rows*HEADS*s.headDim
        );
        trash(qRaw);

        let cache;
        if(s.shared) {
            cache=this.shared[s.attentionType];
            if(!cache) throw new Error(`Missing shared ${s.attentionType} KV cache at layer ${layer.i}`);
        } else {
            let kRaw, vRaw;
            if (!probes && ops.canPair(linear.k,linear.v,rows)) {
                [kRaw,vRaw]=ops.pairedW4(encoder,linear.k,linear.v,pre,rows,garbage);
            } else {
                kRaw=probe("kRaw", ops.w4(encoder,linear.k,pre,rows,garbage), rows*s.headDim);
                vRaw=probe("vRaw", ops.w4(encoder,linear.v,pre,rows,garbage), rows*s.headDim);
            }
            const k=probe(
                "kNormRoPE",
                ops.normRope(encoder,kRaw,rows,1,s.headDim,startPos,norm.k,s.ropeProp,s.ropeBase,garbage),
                rows*s.headDim
            );
            const v=probe("vNorm", ops.rms(encoder,vRaw,rows,s.headDim,null,garbage), rows*s.headDim);
            trash(kRaw);trash(vRaw);
            cache=this.caches[layer.i];
            cache.append(encoder,k,v,rows,startPos,garbage);
            trash(k);trash(v);
            if(s.storeShared) this.shared[s.attentionType]=cache;
        }
        trash(pre);

        profileGroup(encoder, "Attention core");
        const context=probe(
            "attentionContext",
            ops.attention(
                encoder,q,cache.k,cache.v,rows,HEADS,s.headDim,startPos+rows,startPos,
                !s.full,512,garbage
            ),
            rows*HEADS*s.headDim
        );
        trash(q);
        profileGroup(encoder, "Attention output");
        const attnProj=probe("attentionOutput", ops.w4(encoder,linear.o,context,rows,garbage), rows*HIDDEN); trash(context);
        const attnNorm=probe(
            "postAttentionNorm",
            ops.rms(encoder,attnProj,rows,HIDDEN,norm.postAttn,garbage),
            rows*HIDDEN
        );trash(attnProj);
        const attnResidual=probe(
            "attentionResidual",
            ops.addScale(encoder,hidden,attnNorm,nHidden,1,garbage),
            rows*HIDDEN
        );trash(attnNorm);trash(hidden);

        profileGroup(encoder, "MLP");
        const preFfw=probe(
            "preFfw",
            ops.rms(encoder,attnResidual,rows,HIDDEN,norm.preFfw,garbage),
            rows*HIDDEN
        );
        let act;
        if (!probes && ops.canPrefillGate(linear.gate, linear.up, rows)) {
            act = ops.prefillGate(encoder, linear.gate, linear.up, preFfw, rows, garbage);
        } else if (!probes && ops.canPair(linear.gate,linear.up,rows)) {
            act=ops.pairedW4(encoder,linear.gate,linear.up,preFfw,rows,garbage,true);
        } else {
            const gate=probe("mlpGate", ops.w4(encoder,linear.gate,preFfw,rows,garbage), rows*s.intermediate);
            const up=probe("mlpUp", ops.w4(encoder,linear.up,preFfw,rows,garbage), rows*s.intermediate);
            act=probe("mlpActivated",ops.geluMul(encoder,gate,up,rows*s.intermediate,garbage),rows*s.intermediate);
            trash(gate);trash(up);
        }
        trash(preFfw);
        const down=probe("ffwOutput", ops.w4(encoder,linear.down,act,rows,garbage), rows*HIDDEN);trash(act);
        const ffwNorm=probe(
            "postFfwNorm",
            ops.rms(encoder,down,rows,HIDDEN,norm.postFfw,garbage),
            rows*HIDDEN
        );trash(down);
        const ffwResidual=probe(
            "ffwResidual",
            ops.addScale(encoder,attnResidual,ffwNorm,nHidden,1,garbage),
            rows*HIDDEN
        );trash(attnResidual);trash(ffwNorm);

        profileGroup(encoder, "Layer PLE");
        const pg=probe("pleGate", ops.w4(encoder,linear.pleGate,ffwResidual,rows,garbage), rows*PLE);
        const pm=probe("pleModulated", ops.geluPle(encoder,pg,perLayer,rows,layer.i,garbage), rows*PLE);trash(pg);
        const pp=probe("pleProjected", ops.w4(encoder,linear.pleProj,pm,rows,garbage), rows*HIDDEN);trash(pm);
        const pn=probe("pleNormalized", ops.rms(encoder,pp,rows,HIDDEN,norm.postPle,garbage), rows*HIDDEN);trash(pp);
        const out=probe(
            "output",
            ops.addScale(encoder,ffwResidual,pn,nHidden,layer.skipScale,garbage),
            rows*HIDDEN
        );
        trash(ffwResidual);trash(pn);
        return out;
    }
    async forward(tokenIds, startPos, options = {}) {
        return this._exclusive(() => this._forward(tokenIds, startPos, options));
    }
    async _forward(tokenIds,startPos,{diagnostic=false}={}) {
        this._validateForward(tokenIds, startPos);
        let last;
        if (!Number.isInteger(this.prefillBlockSize) || this.prefillBlockSize < 1 || this.prefillBlockSize > PREFILL_BLOCK) {
            throw new Error("Invalid prefill block size");
        }
        try {
            for (let offset = 0; offset < tokenIds.length; offset += this.prefillBlockSize) {
                last?.destroy();
                last = null;
                last = await this._trackedBlock(tokenIds.slice(offset, offset + this.prefillBlockSize), startPos + offset, {diagnostic});
                if (offset + this.prefillBlockSize < tokenIds.length) {
                    try {
                        await this.device.queue.onSubmittedWorkDone();
                    } catch (error) {
                        this._states.active.valid = false;
                        throw error;
                    }
                }
            }
            return last;
        } catch (error) {
            last?.destroy();
            throw error;
        }
    }
    async forwardBlock(tokenIds, startPos, options = {}) {
        return this._exclusive(() => this._trackedBlock(tokenIds, startPos, options));
    }
    async _trackedBlock(tokenIds, startPos, options = {}) {
        const ids = Array.from(tokenIds);
        this._validateForward(ids, startPos);
        if (ids.length > PREFILL_BLOCK) throw new Error("Invalid forward block size");
        this._states.ensureGrowth(startPos + ids.length);
        const state = this._states.active;
        const signature = this._cacheSignature(options.diagnostic);
        try {
            const hidden = await this._runBlock(ids, startPos, options);
            state.tokens.push(...ids);
            state.signature = startPos === 0 || state.signature === signature ? signature : null;
            return hidden;
        } catch (error) {
            // A partially executed block cannot be rolled back by changing lengths.
            state.valid = false;
            throw error;
        }
    }
    async _runBlock(tokenIds, startPos, options = {}) {
        const ownStats = tokenIds.length > 1 && this.prefillPassLimit > 0 && !this.executionStats
            ? newExecutionStats(this.prefillPassLimit) : null;
        if (ownStats) {
            this.executionStats = ownStats;
            setExecutionTest(this.device, ownStats);
        }
        try {
            return await this._forwardBlock(tokenIds, startPos, options);
        } finally {
            setProfilePhase(this.device, null, null);
            if (ownStats) {
                setExecutionTest(this.device, null);
                this.executionStats = null;
            }
        }
    }

    async _forwardBlock(tokenIds,startPos,{diagnostic=false,measureCompute=false}={}) {
        if(!this.loaded) throw new Error("Model not loaded.");
        const stats = this.executionStats;
        const inputStart = stats ? performance.now() : 0;
        setProfilePhase(this.device, "input", startPos);
        const rows=tokenIds.length, inp=await this.inputBuffers(tokenIds);
        if (measureCompute) await this.device.queue.onSubmittedWorkDone();
        if (stats) stats.inputMs += performance.now() - inputStart;

        setProfilePhase(this.device, "forward", startPos);
        const computeStart = measureCompute ? performance.now() : 0;

        // Top-level embedding + PLE projection.
        let encoder=profileEncoder(this.device, "Embedding and top PLE");
        let garbage=[];
        let hidden=this.ops.scale(encoder,inp.embed,rows*HIDDEN,Math.sqrt(HIDDEN),garbage);
        const projected=this.ops.w4(encoder,this.topProj,hidden,rows,garbage);
        const projectedScaled=this.ops.scale(encoder,projected,rows*35*PLE,1/Math.sqrt(HIDDEN),garbage);
        const perLayer=this.ops.pleMix(encoder,projectedScaled,this.pleNorm,inp.ple,rows,garbage);
        garbage.push(inp.embed,inp.ple,projected,projectedScaled);
        submitProfileEncoder(this.device, encoder);
        this.ops.releaseAll(garbage);

        if (diagnostic) {
            const hiddenProbe = await readF32(this.device, hidden, rows * HIDDEN);
            const pleProbe = await readF32(this.device, perLayer, rows * 35 * PLE);

            this.log(
                `[diag top hidden] ${formatStats(finiteStats(hiddenProbe))}`
            );

            this.log(
                `[diag top PLE]    ${formatStats(finiteStats(pleProbe))}`
            );
        }

        // One queue submission per layer. Buffers are never read back to CPU.
        for(const layer of this.layers) {
            encoder=profileEncoder(this.device, "Attention projections");
            garbage=[];

            const stageProbes = diagnostic && layer.i === 1 ? [] : null;

            const encodeStart = stats ? performance.now() : 0;
            const next=this.encodeLayer(
                encoder,
                layer,
                hidden,
                perLayer,
                rows,
                startPos,
                garbage,
                stageProbes
            );

            if (stats) stats.layerEncodeMs += performance.now() - encodeStart;
            submitProfileEncoder(this.device, encoder);
            hidden=next;

            if (stageProbes) {
                this.log("[diag layer 01 stages]");

                for (const p of stageProbes) {
                    const values = await readF32(this.device, p.buffer, p.count);
                    const stats = finiteStats(values);

                    this.log(
                        `  ${p.name.padEnd(20)} ${formatStats(stats)}`
                    );

                    if (stats.nan > 0 || stats.inf > 0) {
                        this.ops.releaseAll(garbage);

                        throw new Error(
                            `First non-finite Layer 1 stage: ${p.name}.`
                        );
                    }
                }
            }

            const releaseStart = stats ? performance.now() : 0;
            this.ops.releaseAll(garbage);
            if (stats) stats.releaseMs += performance.now() - releaseStart;

            // Opt-in benchmark safety fence; default behavior is unchanged.
            if (rows > 1 && this.prefillFenceEvery > 0 && (layer.i + 1) % this.prefillFenceEvery === 0) {
                const fenceStart = stats ? performance.now() : 0;
                await this.device.queue.onSubmittedWorkDone();
                if (stats) {
                    stats.fences++;
                    stats.fenceMs += performance.now() - fenceStart;
                }
            }

            if (diagnostic) {
                const hiddenValues = await readF32(this.device, hidden, rows * HIDDEN);
                const stats = finiteStats(hiddenValues);

                this.log(
                    `[diag layer ${String(layer.i).padStart(2,"0")}] ` + formatStats(stats)
                );

                if (stats.nan > 0 || stats.inf > 0) {
                    throw new Error(
                        `First non-finite hidden state detected at layer ${layer.i}.`
                    );
                }
            }
        }

        // perLayer is no longer needed after layer 34 was submitted.
        this.ops.release(perLayer);

        encoder=profileEncoder(this.device, "Final norm");
        garbage=[];
        const final=this.ops.rms(encoder,hidden,rows,HIDDEN,this.finalNorm,garbage);
        const last=createBuffer(this.device,HIDDEN*4,U.STORAGE|U.COPY_SRC|U.COPY_DST,"last-hidden");
        encoder.copyBufferToBuffer(final,(rows-1)*HIDDEN*4,last,0,HIDDEN*4);
        garbage.push(hidden,final);
        submitProfileEncoder(this.device, encoder);
        this.ops.releaseAll(garbage);

        if (measureCompute) {
            await this.device.queue.onSubmittedWorkDone();
            this.lastBlockComputeMs = performance.now() - computeStart;
        }
        return last;
    }
    async logits(lastHidden, options = {}) {
        return this._exclusive(() => this._logits(lastHidden, options));
    }
    async _logits(lastHidden,{diagnostic=false}={}) {
        const logits=this.ops.emptyF32(this.vocab,"logits");
        const encoder=profileEncoder(this.device, "LM Head");
        const garbage=[];
        for(const c of this.lmChunks) {
            if(this.headReader) this.ops.quantHeadChunk(encoder,lastHidden,c,logits,this.headReader.bits,garbage);
            else this.ops.headChunk(encoder,lastHidden,c.buffer,logits,c.start,c.rows,garbage);
        }
        submitProfileEncoder(this.device, encoder);
        this.ops.releaseAll(garbage);
        const out=await readF32(this.device,logits,this.vocab);
        this.ops.release(logits);

        if (diagnostic) {
            const stats = finiteStats(out);

            this.log(
                `[diag logits] ${formatStats(stats)}`
            );

            this.log(
                `[diag logits first 16] ` + Array.from(out.slice(0, 16))
                    .map(x => Number(x).toExponential(4))
                    .join(" ")
            );
        }

        return out;
    }
    async compactLogits(lastHidden) {
        return this._exclusive(() => this._compactLogits(lastHidden));
    }
    async _compactLogits(lastHidden) {
        const logits = this.ops.emptyF32(this.vocab,"logits");
        const encoder = profileEncoder(this.device, "LM Head");
        const garbage = [];
        let result;
        try {
            for (const c of this.lmChunks) {
                if (this.headReader) this.ops.quantHeadChunk(encoder,lastHidden,c,logits,this.headReader.bits,garbage);
                else this.ops.headChunk(encoder,lastHidden,c.buffer,logits,c.start,c.rows,garbage);
            }
            result = this.ops.encodeArgmax(encoder,logits,this.vocab,garbage);
            submitProfileEncoder(this.device, encoder);
            this.ops.releaseAll(garbage.splice(0));
            return decodeArgmax(await readF32(this.device,result,4),this.vocab);
        } finally {
            this.ops.releaseAll(garbage);
            this.ops.release(logits);
            if (result) this.ops.release(result);
        }
    }

    async greedy(tokenIds, startPos, options = {}) {
        return this._exclusive(() => this._greedy(tokenIds, startPos, options));
    }

    async _greedy(
        tokenIds,
        startPos,
        {
            diagnostic = false,
            compact = false,
        } = {}
    ) {
        const t0 = performance.now();
        const h = await this._forward(
            tokenIds,
            startPos,
            {
                diagnostic,
            }
        );

        let l;
        const t1=performance.now();
        try {
            if (compact && !diagnostic) {
                const result=await this._compactLogits(h);
                result.timing={forwardHostMs:t1-t0,headAndQueueWaitMs:performance.now()-t1};
                return result;
            }
            l = await this._logits(h,{diagnostic});
        } finally {
            h.destroy();
        }

        const finiteLogits = l.reduce((n, v) => n + (Number.isFinite(v) ? 1 : 0), 0);

        if (finiteLogits !== l.length) {
            throw new Error(
                `Non-finite logits: ${l.length - finiteLogits}/${l.length}`
            );
        }

        if (l.every(v => v === l[0])) {
            throw new Error(`Degenerate logits: all ${l.length} values equal ${l[0]}.`);
        }

        const top10 = topK(l, 10);

        return {
            logits: l,
            top10,
            nextTokenId: top10[0].tokenId,
        };
    }

    cacheSummary() {
        let bytes=0, allocatedBytes=0, caches=0;
        for(const c of this.caches) if(c) {
            caches++;
            bytes+=(c.length-c.oldest)*c.headDim*4*2;
            allocatedBytes+=c.capacity*c.headDim*4*2;
        }
        return {caches,bytes,allocatedBytes};
    }

    dispose() {
        if (this._disposed) return;
        if (this._busy) throw new Error("Inference engine busy; await the previous operation");
        this._disposed = true;
        this.loaded = false;
        this.topProj?.dispose();
        this.pleNorm?.destroy();this.finalNorm?.destroy();
        for(const l of this.layers) {
            for(const x of Object.values(l.linear)) x.dispose();
            for(const x of Object.values(l.norm)) x?.destroy?.();
        }
        this._states.dispose();
        for(const c of this.lmChunks) { c.buffer?.destroy(); c.packed?.destroy(); c.scales?.destroy(); }
        this.ops.dispose();
    }
}
