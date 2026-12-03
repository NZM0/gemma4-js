import {GPUOps, validateShaders, uploadF32, uploadU32, readF32, decodeArgmax} from './gpu-runtime.js?v=turbo-prefill-v2';
const report=document.querySelector('#report');
report.textContent='';
const log=message=>{report.textContent+=message+'\n'; console.log(message);};
const assert=(ok,message)=>{if(!ok)throw new Error(message);};
let device,ops;
try {
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter)throw new Error('No WebGPU adapter');
    device=await adapter.requestDevice();
    await validateShaders(device,log);
    device.pushErrorScope('validation');
    ops=new GPUOps(device);
    const U=GPUBufferUsage;
    const m=13,n=19,k=96,groups=k/32;
    const input=Float32Array.from({length:m*k},(_,i)=>Math.sin(i*.17));
    const packed=Uint32Array.from({length:n*k/8},(_,i)=>Math.imul(i+1,2654435761)>>>0);
    const scales=new Uint32Array(Math.ceil(n*groups/2));
    // BF16 0.125, exactly representable; odd scale count tests word packing.
    for(let i=0;i<n*groups;i++) scales[i>>1]|=0x3e00<<((i&1)*16);
    const linear={name:'synthetic',inDim:k,outDim:n,groupSize:32,groups,packed:uploadU32(device,packed,U.STORAGE),scales:uploadU32(device,scales,U.STORAGE)};
    const xb=uploadF32(device,input,U.STORAGE);
    const encoder=device.createCommandEncoder(),garbage=[];
    const out=ops.w4(encoder,linear,xb,m,garbage);
    device.queue.submit([encoder.finish()]);
    ops.releaseAll(garbage);
    const actual=await readF32(device,out,m*n);
    let maxError=0;
    for(let r=0;r<m;r++)for(let o=0;o<n;o++){
        let expected=0;
        for(let j=0;j<k;j++)expected+=input[r*k+j]*(((packed[o*k/8+(j>>3)]>>>((j%8)*4))&15)-8)*.125;
        maxError=Math.max(maxError,Math.abs(expected-actual[r*n+o]));
    }
    assert(maxError<1e-4,'W4 tiled mismatch: '+maxError);
    ops.release(out);xb.destroy();linear.packed.destroy();linear.scales.destroy();
    log('PASS tiled W4 vs independent CPU dot, max error '+maxError);
    for(const kind of ['tie','last','nan','inf','flat']){
        const a=new Float32Array(262144).fill(-3);
        a[257]=4;a[262143]=kind==='last'?5:4;
        if(kind==='nan')a[99]=NaN;
        if(kind==='inf')a[99]=Infinity;
        if(kind==='flat')a.fill(0);
        const b=uploadF32(device,a,U.STORAGE),enc=device.createCommandEncoder(),trash=[];
        const result=ops.encodeArgmax(enc,b,a.length,trash);
        device.queue.submit([enc.finish()]);ops.releaseAll(trash);
        const record=await readF32(device,result,4);ops.release(result);b.destroy();
        if(kind==='tie'||kind==='last')assert(decodeArgmax(record,a.length).nextTokenId===(kind==='tie'?257:262143),'Incorrect argmax '+kind);
        else {let rejected=false;try{decodeArgmax(record,a.length);}catch{rejected=true;}assert(rejected,'Invalid logits accepted '+kind);}
        log('PASS GPU argmax '+kind);
    }
    const error=await device.popErrorScope();if(error)throw error;
    assert(ops.scratch.summary().live===0,'Scratch leak');
    log('PASS scratch '+JSON.stringify(ops.scratch.summary()));
    log('ALL GPU TESTS PASS');
    report.dataset.result='pass';
} catch(error){log('FAIL '+(error.stack??error.message??String(error)));report.dataset.result='fail';}
finally{ops?.dispose();device?.destroy();}
