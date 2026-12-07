// Development-only statistics; imported only when explicitly requested.
export function finiteStats(a) {
    let finite = 0;
    let nan = 0;
    let inf = 0;
    let zeros = 0;
    let subnormals = 0;
    let minNonzeroAbs = Infinity;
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
        const abs = Math.abs(v);
        if (abs === 0) zeros++;
        else {
            minNonzeroAbs = Math.min(minNonzeroAbs, abs);
            if (abs < 2 ** -14) subnormals++;
        }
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
        zeros,
        subnormals,
        minNonzeroAbs: minNonzeroAbs === Infinity ? null : minNonzeroAbs,
        min: finite > 0 ? min : NaN,
        max: finite > 0 ? max : NaN,
        mean,
        std: Number.isFinite(variance) ? Math.sqrt(variance) : NaN,
    };
}

export function formatStats(s) {
    return (
        `finite=${s.finite}/${s.count} zeros=${s.zeros} small=${s.subnormals} ` + `nan=${s.nan} inf=${s.inf} ` + `min=${Number(s.min).toExponential(3)} ` + `max=${Number(s.max).toExponential(3)} ` + `mean=${Number(s.mean).toExponential(3)} ` + `std=${Number(s.std).toExponential(3)}`
    );
}

