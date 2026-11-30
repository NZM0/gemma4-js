import {GPUOps, validateShaders, uploadF32, uploadU32, readF32} from './gpu-runtime.js?v=turbo-phase3d-vector';
const report = document.querySelector('#report');
report.textContent = '';
const log = message => { report.textContent += message + '\n'; console.log(message); };
let device, ops;
try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter');
    device = await adapter.requestDevice();
    await validateShaders(device, log);
    device.pushErrorScope('validation');
    ops = new GPUOps(device);
    const U = GPUBufferUsage;
    function compare(actual, expected, label) {
        let max = 0;
        for (let i = 0; i < actual.length; i++) {
            const error = Math.abs(actual[i] - expected[i]);
            if (!Number.isFinite(actual[i]) || error > 0.0002 * (1 + Math.abs(expected[i]))) {
                throw new Error(`${label} mismatch at ${i}: ${actual[i]} vs ${expected[i]}`);
            }
            max = Math.max(max, error);
        }
        log(`PASS ${label}, max abs error=${max}`);
    }
    for (const bits of [8, 4]) {
        const rows = 19, width = 1536, start = 3;
        const perWord = 32 / bits, mask = (1 << bits) - 1;
        const x = Float32Array.from({length: width}, (_, i) => Math.sin(i * .17) * .25);
        const packed = Uint32Array.from({length: rows * width / perWord}, (_, i) => Math.imul(i + 1, 2654435761) >>> 0);
        const scales = new Uint32Array(rows * 48 / 2);
        scales.fill(0x3c803d00); // alternating BF16 1/32 and 1/64
        const xb = uploadF32(device, x, U.STORAGE);
        const chunk = {rows, start, packed: uploadU32(device, packed, U.STORAGE), scales: uploadU32(device, scales, U.STORAGE)};
        const ref = ops.emptyF32(rows + start), vec = ops.emptyF32(rows + start);
        const encoder = device.createCommandEncoder(), garbage = [];
        ops.vectorEnabled = false;
        ops.quantHeadChunk(encoder, xb, chunk, ref, bits, garbage);
        ops.vectorEnabled = true;
        ops.quantHeadChunk(encoder, xb, chunk, vec, bits, garbage);
        device.queue.submit([encoder.finish()]);
        ops.releaseAll(garbage);
        const a = (await readF32(device, ref, rows + start)).slice(start);
        const b = (await readF32(device, vec, rows + start)).slice(start);
        const cpu = Float32Array.from({length: rows}, (_, r) => {
            let sum = 0;
            for (let j = 0; j < width; j++) {
                const i = r * width + j;
                const raw = (packed[Math.floor(i / perWord)] >>> ((i % perWord) * bits)) & mask;
                const q = raw >= (1 << (bits - 1)) ? raw - (1 << bits) : raw;
                sum += x[j] * q * ((Math.floor(j / 32) & 1) ? 1/64 : 1/32);
            }
            return 30 * Math.tanh(Math.max(-10, Math.min(10, sum / 30)));
        });
        compare(b, a, `INT${bits} vector vs scalar GPU`);
        compare(b, cpu, `INT${bits} vector vs CPU`);
        ops.releaseAll([ref, vec]);
        for (const buffer of [xb, chunk.packed, chunk.scales]) buffer.destroy();
    }
    for (const rows of [1, 3, 7]) {
        const k = 96, n = 19, groups = 3;
        const x = Float32Array.from({length: rows * k}, (_, i) => Math.cos(i * .13));
        const xb = uploadF32(device, x, U.STORAGE);
        const packed = Uint32Array.from({length: n * k / 8}, (_, i) => Math.imul(i+1, 2654435761) >>> 0);
        const scales = new Uint32Array(Math.ceil(n * groups / 2)).fill(0x3d803e00);
        const make = (words) => ({name:'synthetic', inDim:k, outDim:n, groupSize:32, groups, packed:uploadU32(device, words, U.STORAGE), scales:uploadU32(device, scales, U.STORAGE)});
        const a = make(packed), b = make(Uint32Array.from(packed, w => w ^ 0x12345678));
        const enc = device.createCommandEncoder(), waste = [];
        function run(vector) {
            ops.vectorEnabled = vector;
            return [ops.w4(enc,a,xb,rows,waste), ...ops.pairedW4(enc,a,b,xb,rows,waste), ops.pairedW4(enc,a,b,xb,rows,waste,true)];
        }
        const ref = run(false), vec = run(true);
        device.queue.submit([enc.finish()]);
        ops.releaseAll(waste);
        for (let i = 0; i < ref.length; i++) compare(await readF32(device,vec[i],rows*n),await readF32(device,ref[i],rows*n),`Body ${['W4','pair A','pair B','gate'][i]}, rows=${rows}`);
        ops.releaseAll([...ref,...vec]);
        for (const buffer of [xb,a.packed,a.scales,b.packed,b.scales]) buffer.destroy();
    }
    const error = await device.popErrorScope();
    if (error) throw error;
    if (ops.scratch.summary().live !== 0) throw new Error('Scratch leak');
    log('ALL VECTOR GPU TESTS PASS');
} catch (error) { log('FAIL ' + (error.stack ?? error)); }
finally { ops?.dispose(); device?.destroy(); }
