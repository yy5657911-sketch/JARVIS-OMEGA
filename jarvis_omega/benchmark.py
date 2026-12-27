"""Compare complete answers through the assistant core using paired prompts."""

import json
import sys
from dataclasses import asdict

from .core import Assistant
from .providers import Mode, OllamaProvider, ProviderError
from .storage import History, configure_logging


PAIRED_PROMPTS = (
    "In one sentence, explain why the sky looks blue.",
    "What is 6 times 7? Reply in one short sentence.",
    "What is the capital of Japan? Reply in one short sentence.",
)
LANGUAGE_CHECKS = (
    "नमस्ते! अपना परिचय एक छोटे हिंदी वाक्य में दीजिए।",
    "Hi JARVIS, apna short introduction Hinglish mein do.",
)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    configure_logging(None)
    provider = OllamaProvider()
    cases = [(prompt, mode) for prompt in PAIRED_PROMPTS for mode in Mode]
    cases.extend((prompt, Mode.FAST) for prompt in LANGUAGE_CHECKS)
    failed = False
    for prompt, mode in cases:
        history = History()
        record = {"mode": mode.value, "prompt": prompt}
        try:
            record.update(asdict(Assistant(provider, history).converse(prompt, mode)))
        except ProviderError as error:
            failed = True
            record["error"] = str(error)
        finally:
            history.close()
        print(json.dumps(record, ensure_ascii=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
