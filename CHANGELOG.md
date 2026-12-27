# Changes

## 0.1.0-rc.1 — Windows preview

- Run local text chat with Ollama in English, Hindi or Hinglish. Start with private mode to avoid saving turns.
- Keep community state separate from existing installations. Guardian handles operator approvals and lockdown.
- Install the test and optional voice dependencies from SHA-256 pinned Windows wheels.
- Live gesture tracking is disabled. The former MediaPipe installation pulled in an affected Pillow release. An alternative wheel failed Windows checks. Both managed previews and the standalone tracking entry points now reject launches. Offline tests still exercise the gesture logic.
- Project files are available under Apache-2.0. No models, third-party runtimes or user data are bundled.

Live inference, audio devices and camera performance have not been validated. See [installation details](DEPENDENCIES.md) and [privacy guidance](SECURITY.md).
