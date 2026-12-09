// IEEE-754 binary16 conversion with round-to-nearest, ties-to-even.
// Used for host embedding uploads and diagnostic readback; WGSL uses native f16.
const scratch = new DataView(new ArrayBuffer(4));

function roundedShift(value, shift) {
    const base = value >>> shift;
    const remainder = value & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    return base + Number(remainder > halfway || (remainder === halfway && (base & 1) !== 0));
}

export function float32ToHalfBits(value) {
    scratch.setFloat32(0, value, true);
    const bits = scratch.getUint32(0, true);
    const sign = (bits >>> 16) & 0x8000;
    const exponent = (bits >>> 23) & 0xff;
    const fraction = bits & 0x7fffff;

    if (exponent === 0xff) return sign | (fraction ? 0x7e00 : 0x7c00);
    if (exponent > 142) return sign | 0x7c00;
    if (exponent < 102) return sign;

    if (exponent < 113) {
        return sign | roundedShift(fraction | 0x800000, 126 - exponent);
    }

    const result = ((exponent - 112) << 10) + roundedShift(fraction, 13);
    return sign | result;
}

export function halfBitsToFloat32(bits) {
    const sign = (bits & 0x8000) ? -1 : 1;
    const exponent = (bits >>> 10) & 31;
    const fraction = bits & 1023;

    if (exponent === 31) return fraction ? NaN : sign * Infinity;
    if (exponent === 0) return sign * fraction * 2 ** -24;
    return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export const TURBO_BUILD = "turbo-1.1.0";
