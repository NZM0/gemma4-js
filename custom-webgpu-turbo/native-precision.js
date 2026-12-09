// Native FP16 storage specialization; keep FP32 reductions and accumulators.
// Packed half data and native half arrays use the same little-endian bytes.
// Generate WGSL once per pipeline, never inside a GPU inner loop.
export function nativeStorageShader(source, reads = [], writes = []) {
    let code = source;
    for (const name of reads) {
        const scalar = `var<storage,read> ${name}:array<f32>`;
        const vector = `var<storage,read> ${name}:array<vec4<f32>>`;
        const vectorInput = code.includes(vector);
        const declaration = vectorInput ? vector : scalar;
        if (!code.includes(declaration)) throw new Error(`Missing FP32 read binding: ${name}`);
        code = code.replace(declaration, vectorInput
            ? `var<storage,read> ${name}:array<vec4<f16>>`
            : `var<storage,read> ${name}:array<f16>`);
        const access = new RegExp(`\\b${name}\\[[^\\]\\n]+\\]`, "g");
        code = code.replace(access, value => vectorInput ? `vec4<f32>(${value})` : `f32(${value})`);
    }
    for (const name of writes) {
        const declaration = `var<storage,read_write> ${name}:array<f32>`;
        if (!code.includes(declaration)) throw new Error(`Missing FP32 write binding: ${name}`);
        code = code.replace(declaration, `var<storage,read_write> ${name}:array<f16>`);
        const assignment = new RegExp(`(\\b${name}\\[[^\\]\\n]+\\])\\s*=\\s*([^;]+);`, "g");
        let count = 0;
        code = code.replace(assignment, (_, lhs, rhs) => {
            count++;
            return `${lhs} = f16(${rhs});`;
        });
        if (!count) throw new Error(`Missing FP32 output assignment: ${name}`);
    }
    return enableHalf(code);
}

export function enableHalf(code) {
    return code.includes("enable f16;") ? code : "enable f16;\n" + code;
}

// Keep the Gate and Up rounding boundaries that would be present without fusion.
// No intermediate global buffer is needed; the f16 conversion is register-local.
export function nativeFusedGate(source) {
    return source.replace("let z=a[lane];", "let z=f32(f16(a[lane]));")
        .replace("*b[lane];", "*f32(f16(b[lane]));")
        .replace("fn activated(gate:f32, up:f32) -> f32 {", `fn activated(gateRaw:f32, upRaw:f32) -> f32 {
    let gate = f32(f16(gateRaw));
    let up = f32(f16(upRaw));`);
}

// Specialize the shared W4 template to native vec4<f16> before compilation.
export function nativeMixedProjection(source, {head = false, fused = false}) {
    let code = source;
    if (!code.includes("var<storage,read> x:array<u32>")) throw new Error("Missing packed operand binding");
    code = code.replace("var<storage,read> x:array<u32>", "var<storage,read> x:array<vec4<f16>>")
        .replace(/fn half4\(word:vec4<f32>\) -> vec2<u32> \{[\s\S]*?\}/,
            "fn half4(word:vec4<f32>) -> vec4<f16> { return vec4<f16>(word); }")
        .replace(/fn unhalf4\(word:vec2<u32>\) -> vec4<f32> \{[\s\S]*?\}/,
            "fn unhalf4(word:vec4<f16>) -> vec4<f32> { return vec4<f32>(word); }")
        .replace(/fn xWord\(r:u32, j:u32\) -> vec2<u32> \{[\s\S]*?\}/,
            match => {
                const width = match.match(/r \* \((.+?) \/ 2u\)/)?.[1];
                if (!width) throw new Error("Packed operand geometry changed");
                return `fn xWord(r:u32, j:u32) -> vec4<f16> { return x[r * (${width} / 4u) + j]; }`;
            })
        .replace(/(var<workgroup> (?:xt|t[WGU]):array<)vec2<u32>/g, "$1vec4<f16>")
        .replace(/var value=vec2<u32>\(0u\);/g, "var value=vec4<f16>(0.0h);");
    if (head) {
        code = code.replace(
            "out[p.start+row]=select(bitcast<u32>(30.0*tanh(clamp(sums[lane]*xScale(0u)/30.0,-10.0,10.0))), 0x7fc00000u, xInvalid(0u));",
            `let raw = sums[lane] * xScale(0u);
    if ((bitcast<u32>(raw) & 0x7f800000u) == 0x7f800000u) { out[p.start+row] = bitcast<u32>(raw); }
    else { out[p.start+row] = bitcast<u32>(30.0*tanh(clamp(raw/30.0,-10.0,10.0))); }`
        );
    }
    if (!head) {
        // This is the FP16 operand path, never the INT8 invalid-scale path.
        // Its xInvalid helper is identically false. Conversion preserves Inf/NaN.
        const names = /var<storage,read_write> (y|ya|yb):array<u32>/g;
        code = code.replace(names, "var<storage,read_write> $1:array<f16>");
        let count = 0;
        code = code.replace(/(\b(?:y|ya|yb)\[[^\]\n]+\])\s*=\s*select\(bitcast<u32>\((.*?)\), 0x7fc00000u, xInvalid\([^;]*?\)\);/g,
            (_, lhs, rhs) => { count++; return `${lhs} = f16(${rhs});`; });
        if (!count) throw new Error("Packed FP16 output layout changed");
        if (fused) {
            code = code.replace("let z=a[lane]*xScale(r);", "let z=f32(f16(a[lane]*xScale(r)));")
                .replace("*b[lane]*xScale(r)", "*f32(f16(b[lane]*xScale(r)))");
            code = nativeFusedGate(code);
        }
    }
    return enableHalf(code);
}

export function nativeKVWriteShader(sourceHalf, destinationHalf) {
    return `${sourceHalf || destinationHalf ? "enable f16;" : ""}
struct P { hd:u32, capacity:u32, startPos:u32, rows:u32 };
@group(0) @binding(0) var<storage,read> x:array<${sourceHalf ? "f16" : "f32"}>;
@group(0) @binding(1) var<storage,read_write> dst:array<${destinationHalf ? "f16" : "f32"}>;
@group(0) @binding(2) var<uniform> p:P;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let dstRow = (p.startPos + g.x) % p.capacity;
    for (var d = lane; d < p.hd; d += 64u) {
        dst[dstRow * p.hd + d] = ${destinationHalf ? "f16" : "f32"}(x[g.x * p.hd + d]);
    }
}`;
}

// Experimental arithmetic only. Keep storage, operand rounding, product and
// accumulation independent. FP16 addition necessarily consumes FP16 operands;
// an FP32 product is converted at that boundary. Return f32 to retain the
// surrounding shader's storage/reduction interfaces.
export function arithmeticOptions({operand = "fp32", multiplication = "fp32", accumulation = "fp32"} = {}) {
    for (const [name, value] of Object.entries({operand, multiplication, accumulation})) {
        if (!["fp32", "fp16"].includes(value)) throw new Error(`Invalid ${name} precision: ${value}`);
    }
    return Object.freeze({operand, multiplication, accumulation});
}

export function experimentalMacShader(options) {
    const {operand, multiplication, accumulation} = arithmeticOptions(options);
    const a = operand === "fp16" ? "f32(f16(left))" : "left";
    const b = operand === "fp16" ? "f32(f16(right))" : "right";
    const product = multiplication === "fp16" ? "f32(f16(left) * f16(right))" : `${a} * ${b}`;
    const sum = accumulation === "fp16" ? "f32(f16(a) + f16(b))" : "a + b";
    return /* wgsl */`
fn experimentalAdd(a:f32, b:f32) -> f32 { return ${sum}; }
fn experimentalMac(acc:f32, left:f32, right:f32) -> f32 {
    let product = ${product};
    return experimentalAdd(acc, product);
}
fn experimentalDot4(acc:f32, left:vec4<f32>, right:vec4<f32>) -> f32 {
    var result = acc;
    for (var i = 0u; i < 4u; i++) {
        result = experimentalMac(result, left[i], right[i]);
    }
    return result;
}`;
}

export const TURBO_BUILD = "turbo-1.1.0";
