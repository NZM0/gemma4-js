// Full-vocabulary comparisons; no sort of the whole vocabulary and no large
// probability arrays. KL is reference || candidate, after stable softmax.
export function compareLogits(reference, candidate) {
    const n = reference.length;
    if (!n || n !== candidate.length) throw new Error("Logit length mismatch");
    let maxAbs = 0, absSum = 0, squared = 0, aa = 0, bb = 0, ab = 0;
    let maxA = -Infinity, maxB = -Infinity;
    let topA = [], topB = [];
    function add(top, id, value) {
        if (top.length < 10 || value > top.at(-1).value) {
            top.push({id,value});
            top.sort((a,b) => b.value-a.value || a.id-b.id);
            if (top.length > 10) top.pop();
        }
    }
    for (let i = 0; i < n; i++) {
        const a = reference[i], b = candidate[i];
        if (!Number.isFinite(a) || !Number.isFinite(b)) throw new Error(`Nonfinite logits at ${i}`);
        const d = a-b, abs = Math.abs(d);
        maxAbs = Math.max(maxAbs, abs); absSum += abs; squared += d*d;
        aa += a*a; bb += b*b; ab += a*b;
        maxA = Math.max(maxA, a); maxB = Math.max(maxB, b);
        add(topA,i,a); add(topB,i,b);
    }
    let za=0, zb=0, weighted=0;
    for (let i = 0; i < n; i++) {
        const w=Math.exp(reference[i]-maxA);
        za+=w; zb+=Math.exp(candidate[i]-maxB); weighted+=w*(reference[i]-candidate[i]);
    }
    const kl = weighted/za + (maxB + Math.log(zb)) - (maxA + Math.log(za));
    return {n, maxAbs, mae:absSum/n, rmse:Math.sqrt(squared/n), relativeL2:Math.sqrt(squared/Math.max(aa,Number.MIN_VALUE)),
        cosine:aa && bb ? ab/Math.sqrt(aa*bb) : null, klReferenceToCandidate:Math.max(0,kl),
        argmaxMatch:topA[0].id===topB[0].id, top10Overlap:topA.filter(a=>topB.some(b=>b.id===a.id)).length,
        referenceMargin:topA.length>1?topA[0].value-topA[1].value:null, topReference:topA, topCandidate:topB};
}
