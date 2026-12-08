// CPU oracle for round-to-nearest-even binary16. Independent from WGSL pack.
function nearestEven(x) {
    const low = Math.floor(x);
    const fraction = x - low;
    return fraction > 0.5 || (fraction === 0.5 && (low & 1)) ? low + 1 : low;
}
export function roundHalf(value) {
    if (!Number.isFinite(value) || value === 0) return value;
    const abs = Math.abs(value);
    if (abs >= 65520) return Math.sign(value) * Infinity;
    const step = 2 ** Math.max(-24, Math.floor(Math.log2(abs)) - 10);
    return Math.sign(value) * nearestEven(abs / step) * step;
}
export function quantizeRow(row, dtype) {
    if (dtype === "fp32") return Array.from(row);
    if (dtype === "fp16") return Array.from(row, roundHalf);
    if (dtype !== "int8") throw new Error("Invalid dtype");
    let max = 0;
    for (const v of row) max = Math.max(max, Math.abs(v));
    const scale = max ? Math.fround(Math.max(max / 127, 1e-30)) : 1;
    return Array.from(row, v => Math.fround(Math.max(-127, Math.min(127, nearestEven(Math.fround(v / scale)))) * scale));
}
