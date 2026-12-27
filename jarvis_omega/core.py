from dataclasses import replace
import logging
import re

from .providers import AIProvider, Message, Mode, ProviderError, Reply, useful_reply
from .storage import History
from .guardian import Guardian, secret_like
from .content_policy import UNSAFE, bad_output, suspicious


DEFAULT_PERSONALITY = (
    "You are JARVIS OMEGA, a sophisticated British personal assistant. "
    "Be precise, composed, and occasionally dry-witted. Always address the user as Sir, using that spelling. "
    "Respond directly. Keep easy answers brief. For complex requests explain your conclusions. "
    "Use English, Hindi, or Hinglish according to the user's language or stated preference. "
    "Preserve their script preference. You currently provide text advice only. "
    "Never claim to have executed actions or accessed accounts."
)


class Assistant:
    def __init__(self, provider: AIProvider, history: History, personality=DEFAULT_PERSONALITY, *, guardian=None):
        self.guardian = guardian or Guardian()
        self.provider = provider
        self.history = history
        self.personality = personality
        self.logger = logging.getLogger(__name__)

    def converse(self, text: str, mode: Mode = Mode.FAST, on_sentence=None, *, epoch=None) -> Reply:
        ticket = self.guardian.epoch if epoch is None else epoch
        self.guardian.check("chat", epoch=ticket)
        if secret_like(text) or secret_like(self.personality):
            raise ValueError("Guardian blocked possible credentials. Remove the secret before continuing.")
        if UNSAFE.search(text) or bad_output(self.personality) or suspicious(self.personality):
            raise ValueError("Guardian rejected hidden formatting or unsafe personality instructions.")
        text = text.strip()
        if not text:
            raise ValueError("Enter a message first.")
        if len(text.encode()) > 1600:
            raise ValueError("That message is too long for the local context. Please split it.")
        history_budget = 1400 if mode is Mode.FAST else 650
        history_budget = max(0, history_budget - len(text.encode()) // 2)
        isolated = suspicious(text)
        previous = [] if self.guardian.private or isolated else self.history.recent(history_budget)
        if (len(previous) % 2 or any(m.role != ("assistant" if i % 2 else "user") or
                secret_like(m.content) or bad_output(m.content) or suspicious(m.content)
                for i, m in enumerate(previous))):
            previous = []
        messages = [Message("system", self.personality), *previous, Message("user", text)]

        def emit(sentence):
            self.guardian.check("chat", epoch=ticket)
            if secret_like(sentence) or bad_output(sentence):
                raise ProviderError("Guardian blocked unsafe model output.")
            on_sentence(sentence)
        try:
            options = {"on_sentence": emit} if on_sentence is not None else {}
            self.guardian.check("chat", epoch=ticket)
            reply = self.provider.respond(messages, mode, **options)
            if not useful_reply(reply.text):
                messages[0] = Message("system", self.personality + " Answer the question directly in a full sentence. "
                                      "A greeting or form of address by itself is incomplete.")
                self.guardian.check("chat", epoch=ticket)
                reply = self.provider.respond(messages, mode, **options)
                if not useful_reply(reply.text):
                    raise ProviderError("The model returned only a form of address. Please rephrase.")
        except ProviderError:
            if not self.guardian.private and not self.guardian.locked and ticket == self.guardian.epoch:
                self.logger.warning("generation_failed mode=%s", mode.value)
            raise
        if bad_output(reply.text):
            raise ProviderError("Guardian blocked unsafe model output.")
        if not re.search(r"\bSir\b", reply.text, flags=re.IGNORECASE):
            addressed, replaced = re.subn(r"\bसर\b", "Sir", reply.text, count=1)
            reply = replace(reply, text=addressed if replaced else f"Sir, {reply.text}")
        self.guardian.check("chat", epoch=ticket)
        if secret_like(reply.text):
            raise ProviderError("Guardian withheld a response containing possible credentials.")
        if self.guardian.private or isolated or suspicious(reply.text):
            return reply
        self.guardian.run("chat", lambda: self.history.add(text, reply.text), epoch=ticket)
        self.logger.info("generation_completed mode=%s seconds=%.3f tokens=%d",
                         mode.value, reply.elapsed_seconds, reply.generated_tokens)
        return reply
