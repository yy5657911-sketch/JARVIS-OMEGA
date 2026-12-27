# Distribution review

The [Apache License 2.0](LICENSE) covers this project's source, tests and documentation. This source archive contains no dependency wheels, models, datasets, third-party runtime archives or external tracker implementations. Imports, download links and integrity digests do not grant rights to those resources.

The table summarizes the locked Windows distributions. Consult the licenses and notices in the exact wheel before redistributing binaries.

| Locked package | Version | Declared terms and wheel notes |
| --- | --- | --- |
| [NumPy](https://pypi.org/project/numpy/2.5.5/) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [ONNX Runtime](https://pypi.org/project/onnxruntime/1.32.0/) | 1.32.0 | MIT |
| [sounddevice](https://pypi.org/project/sounddevice/0.5.6/) | 0.5.6 | MIT |
| [OpenCV contrib](https://pypi.org/project/opencv-contrib-python/4.13.0.92/) | 4.13.0.92 | MIT packaging, Apache-2.0 OpenCV, separate FFmpeg terms |
| [flatbuffers](https://pypi.org/project/flatbuffers/25.12.19/) | 25.12.19 | Apache 2.0 |
| [protobuf](https://pypi.org/project/protobuf/7.37.1/) | 7.37.1 | BSD-3-Clause |
| [cffi](https://pypi.org/project/cffi/2.1.1/) | 2.1.1 | MIT-0 |
| [packaging](https://pypi.org/project/packaging/26.4/) | 26.4 | Apache-2.0 OR BSD-2-Clause |
| [pycparser](https://pypi.org/project/pycparser/3.12/) | 3.12 | BSD-3-Clause |

MediaPipe remains a source reference only. It is excluded from the installation files.

NumPy and ONNX Runtime include additional component notices. Inspect the OpenCV wheel’s LICENSE-3RD-PARTY.txt for FFmpeg terms and review PortAudio separately for sounddevice. Preserve required notices and check any source or relinking obligations before distributing a binary build. Review each upstream revision and dataset separately.

- [Ollama](https://github.com/ollama/ollama) and [Qwen3](https://huggingface.co/Qwen/Qwen3-4B) are external. Check the exact model digest and terms.
- Voice sources include [Whisper conversion](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-base), [Piper voices](https://huggingface.co/rhasspy/piper-voices), [Kokoro conversion](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) and [Misaki lexicons](https://github.com/hexgrad/misaki). Check individual speaker permissions, model cards, lexicon and training data terms.
- [Indic Tiny TTS English](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-english) credits Sulabh Katiyar, Matcha-TTS, Vocos, SYSPIN and IISc SPIRE Lab for the LIMMITS 2024 corpus.
- Check [OpenCV Zoo](https://github.com/opencv/opencv_zoo) per-model notices, MediaPipe hand and pose assets, DirectML and any external reference code before use. Hash checks establish identity only.

This list records dependencies and research leads. No third-party redistribution clearance is implied.
