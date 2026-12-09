// Mixed projection operands. The original W4/BF16-scale files never change.
// All outputs and nonlinear functions are FP32; integer MACs are i32.
// The FP16 template below is specialized to native f16 before GPU compilation.
export function validateProjectionPrecision(activation = "fp32", projection = "fp32", integerDot = "auto") {
    if (activation === "fp16") throw new Error("Packed FP16 activation retired; use native-fp16");
    validateProjectionTemplate(activation, projection, integerDot);
}

function validateProjectionTemplate(activation, projection, integerDot = "auto") {
    const types = ["fp32", "fp16", "native-fp16", "int8"];
    if (!types.includes(activation) || !["fp32", "fp16", "int8"].includes(projection)) {
        throw new Error("Invalid activation/projection precision");
    }
    if (projection !== "fp32" && activation !== projection && !(activation === "native-fp16" && projection === "fp16")) {
        throw new Error(`${projection} projection requires ${projection} activation storage`);
    }
    if (!["auto", "portable"].includes(integerDot)) throw new Error("Invalid integer dot setting");
}

export const INTEGER_HELPERS = /* wgsl */`
fn packSigned4(value:vec4<i32>) -> u32 {
    let b = bitcast<vec4<u32>>(value) & vec4<u32>(255u);
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}
fn bodySigned4(word:u32) -> vec4<i32> {
    return vec4<i32>(vec4<u32>(word, word >> 4u, word >> 8u, word >> 12u) & vec4<u32>(15u)) - vec4<i32>(8);
}
fn headSigned4(word:u32) -> vec4<i32> {
    let n = vec4<u32>(word, word >> 4u, word >> 8u, word >> 12u) & vec4<u32>(15u);
    return vec4<i32>(n ^ vec4<u32>(8u)) - vec4<i32>(8);
}
fn half4(word:vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(word.xy), pack2x16float(word.zw));
}
fn unhalf4(word:vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(word.x), unpack2x16float(word.y));
}`;

export function integerDotHelper(nativeDot) {
    return nativeDot ? /* wgsl */`
fn dotI8(a:u32, b:u32) -> i32 { return dot4I8Packed(a, b); }`
        : /* wgsl */`
fn dotI8(a:u32, b:u32) -> i32 {
    let products = unpack4xI8(a) * unpack4xI8(b);
    return products.x + products.y + products.z + products.w;
}`;
}

function replaceRequired(text, before, after) {
    if (!text.includes(before)) throw new Error("Projection shader template changed: " + before.slice(0, 70));
    return text.replace(before, after);
}

// All modes pack the *activation* row once, outside the matrix multiply, then
// reuse it for Q/K/V, Gate/Up and the LM head shards within the same encoder.
function activationHelpers(dtype, width) {
    if (dtype === "int8") return /* wgsl */`
fn xBase(r:u32) -> u32 { return r * (${width} / 4u + 1u); }
fn xWord(r:u32, j:u32) -> u32 { return x[xBase(r) + 1u + j]; }
fn xScale(r:u32) -> f32 { return bitcast<f32>(x[xBase(r)]); }
fn xInvalid(r:u32) -> bool { return (x[xBase(r)] & 0x7f800000u) == 0x7f800000u; }
fn xFloat4(r:u32, j:u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(xWord(r, j))); }
`;
    return /* wgsl */`
fn xWord(r:u32, j:u32) -> vec2<u32> {
    let b = r * (${width} / 2u) + j * 2u;
    return vec2<u32>(x[b], x[b + 1u]);
}
fn xScale(r:u32) -> f32 { return 1.0; }
fn xInvalid(r:u32) -> bool { return false; }
fn xFloat4(r:u32, j:u32) -> vec4<f32> { return unhalf4(xWord(r, j)); }
`;
}

function weightVector(word, scale, projection, signed = "bodySigned4") {
    const vector = `vec4<f32>(${signed}(${word})) * ${scale}`;
    return projection === "fp16" ? `unhalf4(half4(${vector}))` : `(${vector})`;
}

function product8({word, scale, row, j, projection}) {
    if (projection === "int8") {
        return `(f32(dotI8(xWord(${row}, ${j}), packSigned4(bodySigned4(${word}))) + dotI8(xWord(${row}, ${j}+1u), packSigned4(bodySigned4(${word} >> 16u)))) * ${scale})`;
    }
    return `(dot(xFloat4(${row}, ${j}), ${weightVector(word, scale, projection)}) + dot(xFloat4(${row}, ${j}+1u), ${weightVector(`${word} >> 16u`, scale, projection)}))`;
}

// Same 128-lane / eight-part reduction and paired Gate/Up topology as Turbo.
export function decodeProjectionShader(reference, dtype, projection, nativeDot, paired = false, activate = false) {
    validateProjectionTemplate(dtype, projection);
    if (dtype === "fp32") return reference;
    let shader = replaceRequired(reference, "var<storage,read> x:array<f32>", "var<storage,read> x:array<u32>");
    shader = replaceRequired(shader, "@compute @workgroup_size(128)", INTEGER_HELPERS + integerDotHelper(nativeDot && projection === "int8") + activationHelpers(dtype, "p.in_dim") + "\n@compute @workgroup_size(128)");
    if (!paired) {
        shader = replaceRequired(shader, `for(var k=0u;k<8u;k+=1u){
                let q=i32((word>>(k*4u))&15u)-8;
                acc+=x[r*p.in_dim+wordIndex*8u+k]*f32(q)*sc;
            }`, `acc += ${product8({word:"word", scale:"sc", row:"r", j:"wordIndex*2u", projection})};`);
        shader = replaceRequired(shader, "y[r*p.out_dim+o]=sums[lane];", "y[r*p.out_dim+o]=select(bitcast<u32>(sums[lane] * xScale(r)), 0x7fc00000u, xInvalid(r));");
        return replaceRequired(shader, "var<storage,read_write> y:array<f32>", "var<storage,read_write> y:array<u32>");
    }
    shader = replaceRequired(shader, `for(var k=0u;k<8u;k+=1u) {
                let v=x[r*p.in_dim+wi*8u+k];
                aa+=v*f32(i32((pa>>(k*4u))&15u)-8)*ca;
                bb+=v*f32(i32((pb>>(k*4u))&15u)-8)*cb;
            }`, `aa += ${product8({word:"pa", scale:"ca", row:"r", j:"wi*2u", projection})};\n            bb += ${product8({word:"pb", scale:"cb", row:"r", j:"wi*2u", projection})};`);
    shader = replaceRequired(shader, "var<storage,read_write> ya:array<f32>", "var<storage,read_write> ya:array<u32>");
    if (activate) {
        shader = replaceRequired(shader, "let z=a[lane];", "let z=a[lane]*xScale(r);");
        shader = replaceRequired(shader, "ya[i]=(0.5*z*(1.0+t))*b[lane];", "ya[i]=select(bitcast<u32>((0.5*z*(1.0+t))*b[lane]*xScale(r)), 0x7fc00000u, xInvalid(r));");
    } else {
        shader = replaceRequired(shader, "var<storage,read_write> yb:array<f32>", "var<storage,read_write> yb:array<u32>");
        shader = replaceRequired(shader, "ya[i]=a[lane]; yb[i]=b[lane];", "ya[i]=select(bitcast<u32>(a[lane]*xScale(r)), 0x7fc00000u, xInvalid(r)); yb[i]=select(bitcast<u32>(b[lane]*xScale(r)), 0x7fc00000u, xInvalid(r));");
    }
    return shader;
}

// Keeps the existing row/output tiling and fused Gate/Up design. Each shared
// tile contains four operands per entry. INT8 tiles hold packed i8 words;
// each eight-input W4 word shares its original BF16 scale. No expansion of
// the full model weights, and no global Gate/Up intermediate when fused.
export function tiledProjectionShader(reference, {rows, k, n}, dtype, projection, nativeDot, fused = false) {
    validateProjectionTemplate(dtype, projection);
    if (dtype === "fp32" || ![8, 16, 32].includes(rows) || k % 8 || (rows * n) % 128 || 128 % n) throw new Error("Invalid mixed tile");
    const header = replaceRequired(replaceRequired(reference.split("var<workgroup> xt:")[0], "var<storage,read> x:array<f32>", "var<storage,read> x:array<u32>"), "var<storage,read_write> y:array<f32>", "var<storage,read_write> y:array<u32>");
    const cols4 = k / 4;
    const count = rows * n / 128;
    const stride = 128 / n;
    const integer = projection === "int8";
    const xType = dtype === "int8" ? "u32" : "vec2<u32>";
    const wType = integer ? "u32" : projection === "fp16" ? "vec2<u32>" : "vec4<f32>";
    const names = fused ? ["G", "U"] : ["W"];
    const decl = names.map(w => `var<workgroup> t${w}:array<${wType},${n * cols4}>;\n${integer ? `var<workgroup> s${w}:array<f32,${n * k / 8}>;` : ""}`).join("\n");
    const acc = names.flatMap(w => Array.from({length: count}, (_, i) => `var a${w}${i}=0.0;`)).join("\n    ");
    const load = names.map(w => {
        const packed = w === "G" ? "wg" : w === "U" ? "wu" : "w";
        const scales = w === "G" ? "sg" : w === "U" ? "su" : "s";
        const convert = word => integer ? `packSigned4(bodySigned4(${word}))` : projection === "fp16" ? `half4(vec4<f32>(bodySigned4(${word})) * sc${w})` : `vec4<f32>(bodySigned4(${word})) * sc${w}`;
        return `var word${w}=0u;
            var sc${w}=0.0;
            if (o < p.out_dim && wi < p.packed_in) {
                word${w}=${packed}[o*p.packed_in+wi];
                let si=o*p.groups+wi/p.words_per_group;
                sc${w}=bitcast<f32>(((${scales}[si/2u] >> ((si%2u)*16u)) & 65535u) << 16u);
            }
            t${w}[i*2u]=${convert(`word${w}`)};
            t${w}[i*2u+1u]=${convert(`word${w} >> 16u`)};
            ${integer ? `s${w}[i]=sc${w};` : ""}`;
    }).join("\n            ");
    const math = names.map(w => {
        const wi = `(lane%${n}u)*${cols4}u+j`;
        const weight = idx => projection === "fp16" ? `unhalf4(t${w}[${idx}])` : `t${w}[${idx}]`;
        const x = idx => dtype === "fp16" ? `unhalf4(xt[${idx}])` : `vec4<f32>(unpack4xI8(xt[${idx}]))`;
        return `let w${w}0=${weight(wi)}; let w${w}1=${weight(`${wi}+1u`)};\n` + Array.from({length: count}, (_, i) => {
            const xi = `(lane/${n}u+${i * stride}u)*${cols4}u+j`;
            const term = integer ? `f32(dotI8(xt[${xi}], w${w}0)+dotI8(xt[${xi}+1u], w${w}1))*s${w}[(${wi})/2u]` : `dot(${x(xi)}, w${w}0)+dot(${x(`${xi}+1u`)}, w${w}1)`;
            return `            a${w}${i} += ${term};`;
        }).join("\n");
    }).join("\n            ");
    const store = Array.from({length: count}, (_, i) => {
        const r = `row+${i * stride}u`;
        const value = fused ? `activated(aG${i}*scale, aU${i}*scale)` : `aW${i}*scale`;
        return `if (${r} < p.m && col < p.out_dim) {
        let scale=xScale(${r});
        y[(${r})*p.out_dim+col]=select(bitcast<u32>(${value}), 0x7fc00000u, xInvalid(${r}));
    }`;
    }).join("\n    ");
    const activation = fused ? `fn activated(gate:f32, up:f32) -> f32 { let z=0.7978845608028654*(gate+0.044715*gate*gate*gate); return (0.5*gate*(1.0+tanh(clamp(z,-10.0,10.0))))*up; }` : "";
    return `${header}
${INTEGER_HELPERS}
${integerDotHelper(nativeDot && integer)}
${activationHelpers(dtype, "p.in_dim")}
var<workgroup> xt:array<${xType},${rows * cols4}>;
${decl}
${activation}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=g.y*${rows}u+lane/${n}u;
    let col=g.x*${n}u+lane%${n}u;
    ${acc}
    for(var base=0u; base<p.in_dim; base+=${k}u) {
        for(var i=lane; i<${rows * cols4}u; i+=128u) {
            let r=g.y*${rows}u+i/${cols4}u;
            let j=base/4u+i%${cols4}u;
            var value=${xType === "u32" ? "0u" : "vec2<u32>(0u)"};
            if(r<p.m && j<p.in_dim/4u) { value=xWord(r,j); }
            xt[i]=value;
        }
        for(var i=lane; i<${n * k / 8}u; i+=128u) {
            let o=g.x*${n}u+i/${k / 8}u;
            let wi=base/8u+i%${k / 8}u;
            ${load}
        }
        workgroupBarrier();
        for(var j=0u; j<${cols4}u; j+=2u) {
            ${math}
        }
        workgroupBarrier();
    }
    ${store}
}`;
}

// Same eight-output / eight-part head reduction and final softcap as Turbo.
// Head W4 uses two's complement, unlike Body W4 offset-binary.
export function headProjectionShader(reference, bits, dtype, projection, nativeDot) {
    validateProjectionTemplate(dtype, projection);
    if (dtype === "fp32") return reference;
    if (![4, 8].includes(bits)) throw new Error("Unsupported head precision");
    let shader = replaceRequired(reference, "var<storage,read> x:array<vec4<f32>>", "var<storage,read> x:array<u32>");
    shader = replaceRequired(shader, "@compute @workgroup_size(64)", INTEGER_HELPERS + integerDotHelper(nativeDot && projection === "int8") + activationHelpers(dtype, "1536u") + "\n@compute @workgroup_size(64)");
    const original = bits === 8 ? "sum+=dot(x[gi*8u+j],decode4(word));" : "sum+=dot(x[gi*8u+j*2u],decode4(word))+dot(x[gi*8u+j*2u+1u],decode4(word>>16u));";
    const term = (index, word) => {
        const w = bits === 8 ? `unpack4xI8(${word})` : `headSigned4(${word})`;
        if (projection === "int8") return `dotI8(xWord(0u,${index}),${bits === 8 ? word : `packSigned4(${w})`})`;
        const v = `vec4<f32>(${w})*scale`;
        return `dot(xFloat4(0u,${index}),${projection === "fp16" ? `unhalf4(half4(${v}))` : `(${v})`})`;
    };
    if (projection === "int8") shader = replaceRequired(shader, "var sum=0.0;", "var sum=0i;");
    shader = replaceRequired(shader, original, bits === 8 ? `sum+=${term("gi*8u+j", "word")};` : `sum+=${term("gi*8u+j*2u", "word")}+${term("gi*8u+j*2u+1u", "word>>16u")};`);
    shader = replaceRequired(shader, "a+=sum*scale;", projection === "int8" ? "a+=f32(sum)*scale;" : "a+=sum;");
    shader = replaceRequired(shader, "var<storage,read_write> out:array<f32>", "var<storage,read_write> out:array<u32>");
    const output = "out[p.start+row]=30.0*tanh(clamp(sums[lane]/30.0,-10.0,10.0));";
    if (dtype === "int8") {
        return replaceRequired(shader, output, `let raw = sums[lane]*xScale(0u);
    if (xInvalid(0u) || (bitcast<u32>(raw) & 0x7f800000u) == 0x7f800000u) { out[p.start+row]=0x7fc00000u; }
    else { out[p.start+row]=bitcast<u32>(30.0*tanh(clamp(raw/30.0,-10.0,10.0))); }`);
    }
    // Template only. Native specialization emits its own non-finite guard.
    return replaceRequired(shader, output, "out[p.start+row]=select(bitcast<u32>(30.0*tanh(clamp(sums[lane]*xScale(0u)/30.0,-10.0,10.0))), 0x7fc00000u, xInvalid(0u));");
}

export const TURBO_BUILD = "turbo-1.1.0";
