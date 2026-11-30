export function compare(a, b) {
    if (a.length !== b.length || !a.length) throw new Error('Invalid vector lengths');
    let maxAbs = 0, squared = 0, refSquared = 0, ab = 0, bb = 0;
    let bestA = 0, bestB = 0;
    for (let i = 0; i < a.length; i++) {
        if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) throw new Error(`Nonfinite value at ${i}`);
        const d = a[i] - b[i];
        maxAbs = Math.max(maxAbs, Math.abs(d));
        squared += d * d;
        refSquared += a[i] * a[i];
        ab += a[i] * b[i];
        bb += b[i] * b[i];
        if (a[i] > a[bestA]) bestA = i;
        if (b[i] > b[bestB]) bestB = i;
    }
    const top = x => Array.from(x.keys()).sort((i,j) => x[j] - x[i] || i-j).slice(0,10);
    const topA = top(a), topB = top(b);
    return { maxAbs, rmse: Math.sqrt(squared/a.length), relativeL2: Math.sqrt(squared/Math.max(refSquared, Number.MIN_VALUE)), cosine: refSquared && bb ? ab/Math.sqrt(refSquared*bb) : null, bestA, bestB, argmaxMatch: bestA === bestB, top10Overlap: topA.filter(i => topB.includes(i)).length, margin: a[topA[0]] - a[topA[1]] };
}
export function parity(m) {
    return m.rmse <= 0.01 && m.maxAbs <= 0.15 && (m.argmaxMatch || m.margin <= 2*m.maxAbs);
}
export function fixture(ids, n) {
    return Array.from({length:n}, (_,i) => ids[i % ids.length]);
}
