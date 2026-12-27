# Windows dependency guide

Use a maintained CPython 3.12 x64 installation with Tk. These locks cover Windows x64 only. The private validation machine had 3.12.10, which is behind on security fixes. Use a current patch build for deployment and repeat the checks there.

## Install from the repository root

Start with new directories. Use a separate installer with support for pip's --python option. Keep it off the application import path. The installer used during verification was pip 26.3.1. Installation contacts PyPI. Stop if a hash, dependency or platform check fails.

```powershell
python -m venv .installer
$installer = ".\.installer\Scripts\python.exe"
& $installer -m pip --isolated install --only-binary=:all: --upgrade pip
python -m venv --without-pip .tests
& $installer -m pip --isolated --python .tests install --only-binary=:all: --require-hashes -r requirements-test.txt
& $installer -m pip --isolated --python .tests check
.\.tests\Scripts\python.exe -E -s -B -m unittest discover -s tests
```

The voice environment is optional. The smoke check below lists inference providers without starting a recording.

```powershell
python -m venv --without-pip .voice
& $installer -m pip --isolated --python .voice install --only-binary=:all: --require-hashes -r requirements-voice.txt
& $installer -m pip --isolated --python .voice check
.\.voice\Scripts\python.exe -I -B -c "import numpy, sounddevice, onnxruntime as ort; print(ort.get_available_providers())"
```

A clean dependency check prints “No broken requirements found.” Missing native DLLs or Windows policy errors require a supported wheel and approved runtime. Keep application controls enabled. Never bypass hash checks or reuse an older installation.

## Advisory decisions

- [Pillow image decoding advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). MediaPipe 0.10.32 brought in Matplotlib and Pillow 13.0.0. No patched Windows wheel was available during review. MediaPipe 0.10.31 failed Windows validation. Live tracking is disabled in the command launchers and assistant. The gesture manifest installs only offline test dependencies. Do not enable live tracking until a corrected dependency chain passes metadata checks, native loading and a consented camera test.
- The [package index](https://github.com/advisories/GHSA-5rjg-fvgr-3xxf), [source packaging](https://github.com/advisories/GHSA-h35f-9h28-mq5c) and [legacy wheel](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) setuptools findings came from an installer vendor label. No pip, pkg_resources or setuptools is installed in the tested application environments. The installer can still report the old label. Keep it separate and updated. Avoid source builds.

## Updating the locks

Resolve in fresh environments. Review all direct and transitive versions, upstream advisories, licensing and wheel tags. Check SHA-256 against the exact PyPI files, then update all affected manifests and third-party notes together. Test each group independently and together. Run the suite and native imports again. The locks do not cover Python, native system libraries, Ollama, models or hardware.
