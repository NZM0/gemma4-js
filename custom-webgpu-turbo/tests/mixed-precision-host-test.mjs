import assert from "node:assert/strict";
import { validateProjectionPrecision } from "../projection-precision.js";
import { PRECISION_PRESETS } from "../precision-config.js";
import { roundHalf, quantizeRow } from "./half-round.js";
import { compareLogits } from "./mixed-metrics.js";
globalThis.GPUBufferUsage = {};
const { mixedProjectionSources } = await import("../gpu-runtime.js");
for (const preset of Object.values(PRECISION_PRESETS)) validateProjectionPrecision(preset.activationDtype, preset.projectionDtype);
for (const [dtype, projection] of [["native-fp16","fp16"],["int8","fp32"],["int8","int8"]]) {
    for (const rows of [8,16,32]) for (const variant of [null,{k:32,n:32}]) for (const native of [false,true]) {
        const shaders=mixedProjectionSources(dtype,projection,native,rows,variant);
        for (const [name, source] of Object.entries(shaders)) {
            assert.equal(typeof source,"string");
            assert.ok(source.includes("fn main"),name);
            assert.equal((source.match(/\{/g)||[]).length,(source.match(/\}/g)||[]).length,name);
        }
    }
}
assert.equal(roundHalf(1),1);
assert.equal(roundHalf(1+2**-12),1);
assert.equal(roundHalf(2**-24),2**-24);
assert.equal(quantizeRow(new Float32Array([0,0,0,0]),"int8").length,4);
const a=new Float32Array([1,2,3]);
const m=compareLogits(a,a);
assert.equal(m.rmse,0); assert.equal(m.klReferenceToCandidate,0); assert.equal(m.argmaxMatch,true);
assert.equal(compareLogits(a,new Float32Array([3,2,1])).argmaxMatch,false);
console.log("PASS preset compatibility, mixed shader generation, half rounding, quantization and logit metrics (host only)");
