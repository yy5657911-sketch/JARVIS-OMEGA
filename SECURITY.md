# Security and privacy

Use a standard Windows account and a trusted local Ollama instance. The client targets 127.0.0.1 on port 11434 with proxies and redirects disabled. Any service controlling that endpoint can read prompts, personality and supplied context. Model output and credential detection are fallible. Keep secrets out of prompts, arguments and transcripts.

This copy uses %LOCALAPPDATA%\JARVIS Omega Community to separate it from existing installations. Normal sessions use Windows CurrentUser DPAPI for conversation data and the optional vault. Programs running as you may access your data. Event logs contain operational metadata. /clear removes conversation rows. Screenshots, sample WAVs, backups, logs and vault entries have separate lifetimes. Exit first and review those files individually before deleting anything. Privacy mode cannot retract requests already sent or clear terminal scrollback.

Confirm only actions you initiated. A website opens outside the local model boundary. Screen captures can include every visible window. Shutdown and restart can lose work. Lockdown applies to the current session. Check camera and microphone indicators yourself, including standalone processes. Never point a tracker at unfamiliar Python files.

## Camera access

Live gesture launchers are disabled in this preview. The guard applies to the assistant and tracking commands. It does not prevent direct calls to internal Python functions or independent native camera diagnostics. Do not run device utilities without informed consent. The archived V2 runtime and tracker code are outside the release.

## Reporting

Use private vulnerability reporting on the hosting service if enabled. Otherwise request a private contact without posting sensitive details. Include version, Windows build, affected module and sanitized reproduction using synthetic inputs. Do not attach local databases, real prompts, identities, screenshots or secrets.
