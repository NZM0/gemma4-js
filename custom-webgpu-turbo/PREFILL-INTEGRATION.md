# Prefill integration — merge manifest

Base archive: `gemma4-js(20261130-031541).zip` (HEAD `65ae7e66b8fd6188f3e3d3bd35540063071a5c7d`). This cumulative merge can be applied to the original snapshot or the previous experimental merge sequence. No weights or tokenizer changes. No Prefix Cache. See `WGSL-TURBO.md` for the test instructions.

CPU/mocked tests: all six scripts passed (Phase 3B, 3C, 3D, 3D-vector, 3D-profile, prefill-profile); JS syntax and HTML script path checks passed. INT8 browser integration subsequently passed on Mac Wide, iPhone Wide (including Auto), and iPhone WideDot4. See `WGSL-TURBO.md` for scope and limitations.

| File | Original SHA-256 | Integrated SHA-256 |
|---|---|---|
| `WGSL-TURBO.md` | `f0571768ea2764bfc1b7ff768daa71794383018e098ec529c5275ccb09ff60a9` | `7992847593dbc35dd836dc7fead848cce3faf9bd28684843c8d8dc40617fd209` |
| `custom-webgpu-turbo/bundled-loader.js` | `c317b5811030015da04727340ac6534b155cba2a96ad2c5a20023da34eb565da` | `6a50a8c8dbdbb6abee6a87c47904e9585519b232aba75eb02c11d67f76f6e695` |
| `custom-webgpu-turbo/gemma4-webgpu.js` | `161fcd3e5acdfa16976dc65d16ff2dd9cc064a9f2d0e5c3f16d42c8ebe465d15` | `caf49a93300f2b6991749f5a1b9b11580e413124f37e5771ab9a577611169d32` |
| `custom-webgpu-turbo/gpu-runtime.js` | `7b974418e7968c0b53bd283ffaed07136790468889f48a8cbd178bacb9288d1b` | `ed6022e15a0b6c39bceb3318ab43bd4c0585245701f03cdc42ad9a6c5965564e` |
| `custom-webgpu-turbo/index.html` | `fe2f35b165f0a28033a4ed205275f1dccdc51cb4ddf9b0161d9373e7e8a75262` | `f08cd4657b5dfcb1252e48b47741d209952d525858d83f0d3d0426c0e7d3daf3` |
| `custom-webgpu-turbo/main.js` | `911c62cf60e589cf4d7c990da6896e4a3540c79962ff57b7c665cf0a68d91fde` | `6014748b8e224f2e2ab8c2d96abc0961751b10409d67225ee2dec104492b8e47` |
| `custom-webgpu-turbo/phase3c-gpu-test.js` | `fcec2442de2c70fd5794085258eba912e93845e185d1895c29e55fb888f682b0` | `a4393f97287071292210c83d7add8fa7f764e31cae5bc5b0aad37a8914016ef4` |
| `custom-webgpu-turbo/phase3c-test.html` | `62f84f70ff6cce63b1f020071d937a159ecd7c654c7de8afb8ee8718b164e9b0` | `a4321ec799caa3ce915e77140bc23d8abc40182578be70297e3ada51c9d08d63` |
| `custom-webgpu-turbo/phase3d-gpu-test.js` | `6db1fa49bf6856ccf5ec6a3da2b55e573b5803872eaacf409fa931d7e88c4cf4` | `5d87d6a45e1912405a789dddc5ee9e9135b45403e11056c53c014a280ac25c42` |
| `custom-webgpu-turbo/phase3d-profile-test.mjs` | `c44170001f7b0eebcadd97a1a019ad3a4221bebc82a320a03f3b228db98848a2` | `59b5dfacaff33a7efc060e0420e0cc4969e18d4130644b60a170fad4553dd6ae` |
| `custom-webgpu-turbo/phase3d-test.html` | `3dda21337ea20ab3d9dc4fb5f1d8a053e5649908ed748f94e93672c5ebefe08f` | `99764851a20a4941d7229f13fe17bb3b309ed759b9ddd3180811ef7135e94f01` |
| `custom-webgpu-turbo/phase3d-vector-gpu-test.js` | `c1e42840148c0f780bc31998b84ad6f1797fa305181656fe40fd1b5dbb4f31df` | `899b5bcc95a9280a2182351d50f8b93a6892b9fd2d8a84b97fa8653772fa0e54` |
| `custom-webgpu-turbo/phase3d-vector-test.html` | `e5ff1d628055e23c820df0c54e91e7539f6b848ef9cc0c3b56ac4b25e8a83620` | `1d65a1ef27ccc6d635e5950f296c514589fb5fb702afd345176d027045b671c1` |
| `custom-webgpu-turbo/phase3e-test.html` | `3badd068afdc737953504f8dbb50e0498b6e857fbd791c314328e7ff5ec5736d` | `f6781affc62532d798beeacd99581327e402cb0f2522acf616424a28c5a88a4c` |
| `custom-webgpu-turbo/phase3e-test.js` | `482517dd594463f06fc4382d40cee0c781580cd0090beb133b59f580ba4d84d1` | `31bb261c2b0caa07a081b61dea2ea3268d9da642d3c1e1c5f16ebd7427c95595` |
| `custom-webgpu-turbo/prefill-profile-test.mjs` | `new` | `24fd1ef747fb090264ba05f3f67b0711159d426f48a5d6de18417e077c117c12` |
| `custom-webgpu-turbo/prefill-profile.js` | `new` | `ca089a16b3fe230c05a108d3d8f5d2cfcac80fcc8c5c53cfab7818e0e2fabbd0` |
| `custom-webgpu-turbo/prefill-release-test.html` | `new` | `a04ec46d8d55dcc1aab1cb081c52538c33907400d578fa486993e5db8e1e51b1` |
| `custom-webgpu-turbo/prefill-release-test.js` | `new` | `7aa8242115ae2ce8ec58c05acb10283141ecddd12cb8d23cb81c4d508cb427cb` |

## Release documentation additions

Root `README.md` updated from the base snapshot; three raw validation reports added under `validation/`. All JavaScript and HTML files remain byte-identical to the tested cumulative integration archive.
