# JARVIS OMEGA

A Windows assistant prototype for English, Hindi and Hinglish. The text client sends chat to local Ollama. Guardian separates chat from operator commands. Optional modules explore offline speech and hand tracking.

**Windows preview · Apache-2.0** · [Release notes](CHANGELOG.md) · [Dependency guide](DEPENDENCIES.md)

> **Live gesture tracking is disabled.** Neither the legacy preview nor V2 starts from the assistant. Standalone tracking commands also exit. Offline gesture tests remain available. Installing extra packages will not enable tracking.

## Try Guardian offline

From the repository root with Python 3.12, run this before installing Ollama or downloading a model.

```powershell
python -E -s -B -m jarvis_omega.guardian_demo
```

Look for six PASS lines. The demo runs the real Guardian policy with simulated decisions. Each action only adds a word to an in-memory list. It never captures your screen, moves the pointer or sends a chat message.

Compare the screenshot rows. Private mode blocks the request before a prompt. Declining produces only `prompt`. Approving produces `prompt + ran`. Lockdown blocks even chat. A mismatch prints FAIL and sets exit code 1.

If a result differs, report the row, Python version and operating system. Leave out local paths and private data. For security concerns follow [SECURITY.md](SECURITY.md).

## Run the text client

Use a trusted, unsynced checkout on Windows x64 with a maintained Python build compatible with Python 3.12. The CLI uses the standard library. Install [Ollama](https://ollama.com/) separately and review the [model](https://ollama.com/library/qwen3:4b) before downloading. Start Ollama, then run in PowerShell from this folder.

```powershell
ollama pull qwen3:4b
python -E -s -B -m jarvis_omega --private
```

The pull needs network access. Skip it if the model is already available. Use /guardian to check the session. Try “Explain why the sky is blue in Hindi.” Switch with /fast and /deep. Use /lockdown to stop this session's managed actions and /quit to exit. If chat fails, check the local service and the exact tag with `ollama list`.

Start with --private for text without saved turns. With --ephemeral the app retains session context in memory and can still request desktop actions. Without either option it persists protected history. Read [privacy and security](SECURITY.md) before enabling any additional features.

## Verify the checkout

Use the [Windows installation guide](DEPENDENCIES.md) to create the isolated test environment. From the repository root run the following command. Tests use synthetic inputs and include Windows protection and process checks.

```powershell
.\.tests\Scripts\python.exe -E -s -B -m unittest discover -s tests
```

## Feature status

| Feature | Scope of this release |
| --- | --- |
| Text chat | Standard library plus a separately managed Ollama service. No model is bundled. |
| Voice | Python dependencies verified. Speech requires separate assets and device checks. Review [asset digests](jarvis_omega/asset_integrity.py), [setup](jarvis_omega/voice_setup.py) and [third-party terms](THIRD_PARTY.md) before downloading. |
| Gesture experiments | Offline tests only. Live MediaPipe tracking is disabled because of the dependency issue described in [DEPENDENCIES.md](DEPENDENCIES.md). The managed V2 archive is absent. |

Standalone experiments may open devices or execute tracker code from an external directory. Only use reviewed inputs. No live model or hardware validation is claimed. See [contributing](CONTRIBUTING.md) and [security reporting](SECURITY.md).

## License

Project source, tests and documentation are licensed under the [Apache License, Version 2.0](LICENSE). External software, models and datasets retain their own terms. See [third-party notes](THIRD_PARTY.md).
