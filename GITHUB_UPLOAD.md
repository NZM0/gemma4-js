# Update the existing GitHub repository

Preserve the existing clone, history, remote and model files. Do not run git init or force push.

```sh
cd ~/Documents/gemma4-js
git status --short
git remote -v
# Review existing local edits before applying an update.
rsync -av ~/Downloads/gemma4-js-release-update-hf/ ./
git status --short
git diff --stat
git diff --check
git check-ignore turbo-distribution/manifest.json
```

Reuse the existing generated distribution if needed (no reconversion):

```sh
rsync -av ~/Downloads/gemma4-js/turbo-distribution/ ./turbo-distribution/
```

Review README, model terms, and the staged file list before committing. Stage only the intended update:

```sh
git add .gitignore README.md PROJECT_LAYOUT.md GITHUB_UPLOAD.md WGSL-TURBO.md index.html custom-webgpu/gpu-runtime.js custom-webgpu-turbo tools/prepare_turbo_distribution.py tools/test_turbo_distribution.py serve_bundled.py test_bundled.py test_range.mjs PHASE4-BUNDLED.md validation
git diff --cached --stat
git diff --cached --check
git commit -m "Add validated Gemma 4 WGSL Turbo runtime"
git push origin main
```

Use the current branch instead of main if appropriate. Existing Pages settings (main/root) need not change. Check the live site after push. The original Hugging Face distribution remains usable; Remote Turbo hosting uses NZM0/gemma-4-E2B-it-webgpu-turbo; publish its weights before testing the default Turbo mode. Do not upload model weights or private TLS keys to GitHub.
