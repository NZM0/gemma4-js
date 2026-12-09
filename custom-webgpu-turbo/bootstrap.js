// A classic entry point can report failures that prevent ES modules from running.
(() => {
    "use strict";

    const script = document.currentScript;
    const build = "turbo-1.1.0";
    const output = document.getElementById(script.dataset.output);
    const status = document.getElementById(script.dataset.status);
    const controls = script.dataset.controls.split(" ").map(id => document.getElementById(id));

    function fail(error) {
        for (const control of controls) control.disabled = true;
        if (status) status.textContent = "INIT ERROR";
        output.textContent += `\nINITIALIZATION FAILED (${build}): ${error?.message ?? String(error)}\n`;
        output.textContent += "Open the release page in a new tab after clearing stale site data. Check the served directory and browser console.\n";
        console.error(error);
    }

    async function start() {
        if (!navigator.gpu || typeof GPUBufferUsage === "undefined") {
            throw new Error("WebGPU unavailable. Use HTTPS or localhost with a WebGPU-capable browser.");
        }

        const entry = new URL(script.dataset.entry, script.src);
        const module = await import(entry.href);

        if (module.TURBO_BUILD !== build) {
            throw new Error(`Entry build mismatch: ${module.TURBO_BUILD ?? "old/unversioned"}; expected ${build}`);
        }

        if (status) status.textContent = "IDLE";
        for (const control of controls) control.disabled = false;
    }

    start().catch(fail);
})();
