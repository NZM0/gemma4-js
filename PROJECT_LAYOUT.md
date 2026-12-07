# Project layout

```text
gemma4-js/
├── .nojekyll
├── .gitignore
├── README.md
├── GITHUB_UPLOAD.md
├── index.html
├── package.json
├── tools/
├── tokenizer/
│   └── gemma4/
├── node-reference/
├── browser-tfjs-webgl-original/
├── browser-tfjs-webgl-distribution/
├── custom-webgpu/             # unified base: FP32 / Native FP16 / INT8 KV
│   └── tests/                  # base runtime development and regression tests
├── custom-webgpu-turbo/        # optimized independent runtime and tests
├── validation/                 # recorded Mac and iPhone results
├── serve_bundled.py             # trusted-LAN HTTPS Range server
├── WGSL-TURBO.md
├── turbo-distribution/         # generated CORE without head + INT8/INT4; ignored
├── distribution-analysis/       # generated/diagnostic
└── webgpu-distribution/         # local generated weights; not committed
```

The five runtime paths are grouped into two families. All base WebGPU precision
presets share a single implementation; Turbo remains separate.
