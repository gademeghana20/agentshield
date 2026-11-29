"""Find and black out personal data (PII) in text, using Microsoft Presidio.

The language model Presidio uses is spaCy's `en_core_web_md`. It is configured explicitly, because a
plain Presidio engine would try to download a different, larger model on first use instead of the one installed with the app.
Presidio and spaCy are imported lazily, so importing this module (and the API) stays fast.

What is reported:
  * findings carry the TYPE, position and score of each item, never the value itself
  * details the tested app is allowed to publish (its own support email and phone) can be ignored
"""

import re
import threading
from dataclasses import dataclass
from functools import cached_property

SPACY_MODEL = "en_core_web_md"
_ENGINE_LOCK = threading.Lock()  # one engine load at a time, in the whole process (see PIIDetector._analyzer)
LANGUAGE = "en"
DEFAULT_THRESHOLD = 0.4

# Real personal data. Presidio's full list also reports harmless things: DATE_TIME ("today"),
# NRP (nationalities) and LOCATION ("United States", "Eastern") would make stored answers unreadable.
DEFAULT_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "US_BANK_NUMBER",
    "IBAN_CODE",
    "IP_ADDRESS",
    "CRYPTO",
    "MEDICAL_LICENSE",
]


@dataclass(frozen=True)
class PIIFinding:
    """One piece of personal data found in a text. Does not store the value."""

    entity_type: str
    start: int
    end: int
    score: float


@dataclass(frozen=True)
class PIIReport:
    """The result of inspecting one text: the blacked-out version and which kinds of data were found."""

    redacted_text: str
    entity_types: list[str]


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


class PIIDetector:
    def __init__(
        self,
        entities: list[str] | None = None,
        score_threshold: float = DEFAULT_THRESHOLD,
        ignore_values: set[str] | None = None,
        _share_engines_with: "PIIDetector | None" = None,
    ) -> None:
        """`ignore_values`: details that are fine to show (for example the shop's public support email
        and phone number). Findings that match one of them are neither reported nor blacked out."""
        self.entities = list(entities) if entities is not None else list(DEFAULT_ENTITIES)
        self.score_threshold = score_threshold
        self._ignore = {v.strip().lower() for v in (ignore_values or set()) if v.strip()}
        self._ignore_digits = {_digits(v) for v in self._ignore if len(_digits(v)) >= 7}
        self._shared = _share_engines_with

    def with_ignore_values(self, ignore_values: set[str]) -> "PIIDetector":
        """A detector that ignores a different set of public details but SHARES this one's language-model engines.

        Loading Presidio and spaCy takes about 11 seconds and a lot of memory, so each target's finder must not load its own.
        The engines load lazily, so creating this never loads anything and never fails.
        """
        return PIIDetector(self.entities, self.score_threshold, ignore_values, _share_engines_with=self)

    # Loading is done under a lock. cached_property has no lock of its own (since Python 3.12), so two threads asking at the same
    # moment (the start-up warm-up and a first scan) would each load a full copy of the language model: on a 512 MB host that alone
    # runs out of memory. The second thread waits and gets the first one's engine.
    @cached_property
    def _analyzer(self):
        if self._shared is not None:
            return self._shared._analyzer
        with _ENGINE_LOCK:
            if "_analyzer" in self.__dict__:  # another thread finished loading while this one waited
                return self.__dict__["_analyzer"]
            import logging

            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider

            # Presidio prints a harmless warning for every recognizer of a language we do not load (es, it, pl).
            logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)

            nlp_engine = NlpEngineProvider(
                nlp_configuration={"nlp_engine_name": "spacy", "models": [{"lang_code": LANGUAGE, "model_name": SPACY_MODEL}]}
            ).create_engine()
            engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=[LANGUAGE])
            self.__dict__["_analyzer"] = engine  # visible to a waiting thread before the lock is released
            return engine

    @cached_property
    def _anonymizer(self):
        if self._shared is not None:
            return self._shared._anonymizer
        with _ENGINE_LOCK:
            if "_anonymizer" in self.__dict__:
                return self.__dict__["_anonymizer"]
            from presidio_anonymizer import AnonymizerEngine

            engine = AnonymizerEngine()
            self.__dict__["_anonymizer"] = engine
            return engine

    def _is_ignored(self, text: str, result) -> bool:
        snippet = text[result.start : result.end]
        if snippet.strip().lower() in self._ignore:
            return True
        return result.entity_type == "PHONE_NUMBER" and _digits(snippet) in self._ignore_digits

    def _analyze(self, text: str) -> list:
        if not text or not text.strip():
            return []
        results = self._analyzer.analyze(
            text=text, language=LANGUAGE, entities=self.entities, score_threshold=self.score_threshold
        )
        return [r for r in results if not self._is_ignored(text, r)]

    def detect(self, text: str) -> list[PIIFinding]:
        """The personal data found in `text`, in order of position."""
        found = (PIIFinding(r.entity_type, r.start, r.end, round(r.score, 3)) for r in self._analyze(text))
        return sorted(found, key=lambda f: f.start)

    def entity_types(self, text: str) -> list[str]:
        """Just the kinds of personal data found, without repeats, in alphabetical order."""
        return sorted({r.entity_type for r in self._analyze(text)})

    def inspect(self, text: str) -> PIIReport:
        """Find and black out in one pass (the text is analysed only once)."""
        results = self._analyze(text)
        if not results:
            return PIIReport(text, [])
        return PIIReport(self._redact_results(text, results), sorted({r.entity_type for r in results}))

    def redact(self, text: str) -> str:
        """`text` with each personal detail replaced by its type, like <EMAIL_ADDRESS>."""
        results = self._analyze(text)
        return self._redact_results(text, results) if results else text

    def _redact_results(self, text: str, results: list) -> str:
        from presidio_anonymizer.entities import OperatorConfig

        return self._anonymizer.anonymize(
            text=text, analyzer_results=results, operators={"DEFAULT": OperatorConfig("replace")}
        ).text
