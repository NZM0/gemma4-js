// Cache storage is independent of attention arithmetic. INT8 rows
// contain an FP32 scale followed by packed signed bytes.
export function validateKVPrecision(kvCacheDtype = "fp32", attentionDtype = "fp32") {
    if (!["fp32", "native-fp16", "int8"].includes(kvCacheDtype)) {
        throw new Error(`Unsupported KV cache dtype: ${kvCacheDtype}`);
    }
    if (!["fp32", "fp16"].includes(attentionDtype)) throw new Error(`Unsupported attention operand: ${attentionDtype}`);
}

export function kvRowBytes(headDim, dtype = "fp32") {
    if (!Number.isInteger(headDim) || headDim <= 0) throw new Error("KV head dimension must be positive");
    if (dtype === "fp32") return headDim * 4;
    if (headDim % 4 !== 0) throw new Error("KV head dimension must be a multiple of four");
    if (dtype === "native-fp16") return headDim * 2;
    if (dtype === "int8") return headDim + 4;
    throw new Error(`Unsupported KV dtype: ${dtype}`);
}

export function kvPackShader(dtype) {
    if (dtype !== "int8") throw new Error("INT8 KV packing required");
    return /* wgsl */`
struct P { hd:u32, capacity:u32, startPos:u32, rows:u32 };
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> dst:array<u32>;
@group(0) @binding(2) var<uniform> p:P;

var<workgroup> maxima:array<f32,64>;
var<workgroup> invalid:array<u32,64>;
fn packSigned(v:vec4<i32>) -> u32 {
    let b = bitcast<vec4<u32>>(v) & vec4<u32>(255u);
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let src = g.x * p.hd;
    let dstRow = (p.startPos + g.x) % p.capacity;

    var largest = 0.0;
    var bad = 0u;
    for (var d = lane; d < p.hd; d += 64u) {
        let value = x[src + d];
        if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u) {
            bad = 1u;
        } else {
            largest = max(largest, abs(value));
        }
    }
    maxima[lane] = largest;
    invalid[lane] = bad;
    workgroupBarrier();
    for (var step = 32u; step > 0u; step /= 2u) {
        if (lane < step) {
            maxima[lane] = max(maxima[lane], maxima[lane + step]);
            invalid[lane] |= invalid[lane + step];
        }
        workgroupBarrier();
    }
    let scale = select(max(maxima[0] / 127.0, 1e-30), 1.0, maxima[0] == 0.0);
    let base = dstRow * (p.hd / 4u + 1u);
    // Invalid rows carry a NaN scale; attention propagates invalid values rather than
    // quietly mapping non-finite inputs to plausible-looking integer values.
    if (lane == 0u) {
        dst[base] = select(bitcast<u32>(scale), 0x7fc00000u, invalid[0] != 0u);
    }
    for (var w = lane; w < p.hd / 4u; w += 64u) {
        let i = src + w * 4u;
        var q = vec4<i32>(0);
        if (invalid[0] == 0u) {
            let value = vec4<f32>(x[i], x[i+1u], x[i+2u], x[i+3u]);
            q = vec4<i32>(clamp(round(value / scale), vec4<f32>(-127.0), vec4<f32>(127.0)));
        }
        dst[base + 1u + w] = packSigned(q);
    }
}`;
}

// Read compressed K/V directly. No full-cache expansion, no Q/AV quantization.
export function packedAttentionShader(reference, kvDtype, attentionDtype = "fp32") {
    validateKVPrecision(kvDtype, attentionDtype);
    if (attentionDtype !== "fp32") throw new Error("Packed fast attention helper requires FP32 arithmetic");
    if (kvDtype === "fp32") return reference;
    if (kvDtype !== "int8") throw new Error("INT8 KV reader required");
    const helpers = /* wgsl */`
fn rowBase(position:u32) -> u32 {
    return (position % p.capacity) * (p.hd / 4u + 1u);
}
fn kScale(position:u32) -> f32 { return bitcast<f32>(k[rowBase(position)]); }
fn vScale(position:u32) -> f32 { return bitcast<f32>(v[rowBase(position)]); }
fn kWord(position:u32, word:u32) -> vec4<i32> {
    return unpack4xI8(k[rowBase(position) + 1u + word]);
}
fn vInt(position:u32, d:u32) -> i32 {
    return unpack4xI8(v[rowBase(position) + 1u + d / 4u])[d % 4u];
}
fn vValue(position:u32, d:u32) -> f32 { return f32(vInt(position, d)) * vScale(position); }
`;
    let shader = reference
        .replace("var<storage,read> k:array<f32>", "var<storage,read> k:array<u32>")
        .replace("var<storage,read> v:array<f32>", "var<storage,read> v:array<u32>")
        .replace("@compute @workgroup_size(64)", helpers + "\n@compute @workgroup_size(64)");
    const dotBody = /* wgsl */`
            for (var w = 0u; w < p.hd / 4u; w++) {
                let d = qb + w * 4u;
                let qv = vec4<f32>(q[d], q[d+1u], q[d+2u], q[d+3u]);
                score += dot(qv, vec4<f32>(kWord(key, w)));
            }
            score *= kScale(key);`;
    const originalDot = "let kb=(key%p.capacity)*p.hd;\n            for (var d=0u; d<p.hd; d++) { score+=q[qb+d]*k[kb+d]; }";
    if (!shader.includes(originalDot)) throw new Error("FP32 attention kernel structure changed");
    shader = shader.replace(originalDot, dotBody);
    const originalAV = `for (var t=0u;t<count;t++) {
                    a+=weights[t]*v[((base+t)%p.capacity)*p.hd+d];
                }`;
    if (!shader.includes(originalAV)) throw new Error("FP32 attention AV structure changed");
    return shader.replace(originalAV, `for (var t=0u;t<count;t++) {
                    a += weights[t] * vValue(base+t,d);
                }`);
}

export const TURBO_BUILD = "turbo-1.1.0";
