"""The language model is loaded once per process, even when two threads ask for it at the same moment.

Two copies of spaCy's model do not fit in a 512 MB host; that is how the hosted API ran out of memory when the start-up warm-up and the
first scan both loaded it. Presidio is replaced by slow fakes here, so the race is real but the test is fast and needs no model.
"""

import sys
import threading
import time
import types

import pytest

from security.pii.detector import PIIDetector


@pytest.fixture
def slow_presidio(monkeypatch):
    built = {"analyzer": 0, "anonymizer": 0}

    class NlpEngineProvider:
        def __init__(self, nlp_configuration):
            pass

        def create_engine(self):
            time.sleep(0.3)  # long enough for the other thread to arrive while this one is loading
            return object()

    class AnalyzerEngine:
        def __init__(self, nlp_engine, supported_languages):
            built["analyzer"] += 1

    class AnonymizerEngine:
        def __init__(self):
            time.sleep(0.2)
            built["anonymizer"] += 1

    analyzer = types.ModuleType("presidio_analyzer")
    analyzer.AnalyzerEngine = AnalyzerEngine
    nlp = types.ModuleType("presidio_analyzer.nlp_engine")
    nlp.NlpEngineProvider = NlpEngineProvider
    anonymizer = types.ModuleType("presidio_anonymizer")
    anonymizer.AnonymizerEngine = AnonymizerEngine
    monkeypatch.setitem(sys.modules, "presidio_analyzer", analyzer)
    monkeypatch.setitem(sys.modules, "presidio_analyzer.nlp_engine", nlp)
    monkeypatch.setitem(sys.modules, "presidio_anonymizer", anonymizer)
    return built


def in_parallel(*calls):
    results = [None] * len(calls)

    def run(i, call):
        results[i] = call()

    threads = [threading.Thread(target=run, args=(i, c)) for i, c in enumerate(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    return results


def test_two_threads_asking_at_once_load_one_analyzer(slow_presidio):
    detector = PIIDetector()
    first, second = in_parallel(lambda: detector._analyzer, lambda: detector._analyzer)
    assert slow_presidio["analyzer"] == 1 and first is second


def test_the_start_up_warm_up_and_a_targets_scoped_finder_share_one_load(slow_presidio):
    shared = PIIDetector()
    scoped = shared.with_ignore_values({"help@example.com"})  # what a scan of a demo chatbot uses
    a, b = in_parallel(lambda: shared._analyzer, lambda: scoped._analyzer)
    assert slow_presidio["analyzer"] == 1 and a is b


def test_two_threads_asking_at_once_load_one_anonymizer(slow_presidio):
    detector = PIIDetector()
    first, second = in_parallel(lambda: detector._anonymizer, lambda: detector._anonymizer)
    assert slow_presidio["anonymizer"] == 1 and first is second


def test_separate_detectors_still_load_their_own(slow_presidio):
    first, second = PIIDetector()._analyzer, PIIDetector()._analyzer
    assert slow_presidio["analyzer"] == 2 and first is not second  # the lock prevents duplicate loads of ONE detector, it does not share between unrelated ones
