from __future__ import annotations

import sys
import types

from ragbench.metrics import memory_nlp


class _FakeF1:
    def item(self) -> float:
        return 0.75


class _FakeBERTScorer:
    initializations = 0
    calls: list[tuple[list[str], list[str], bool]] = []

    def __init__(self, *, lang: str, rescale_with_baseline: bool) -> None:
        assert lang == "en"
        assert rescale_with_baseline is True
        type(self).initializations += 1

    def score(self, candidates: list[str], references: list[str], *, verbose: bool):
        type(self).calls.append((candidates, references, verbose))
        return None, None, _FakeF1()


def test_bert_score_metrics_reuses_one_scorer(monkeypatch) -> None:
    fake_module = types.ModuleType("bert_score")
    fake_module.BERTScorer = _FakeBERTScorer
    monkeypatch.setitem(sys.modules, "bert_score", fake_module)
    monkeypatch.setattr(memory_nlp, "_bert_scorer", None)
    _FakeBERTScorer.initializations = 0
    _FakeBERTScorer.calls = []

    assert memory_nlp.bert_score_metrics("prediction one", "gold one") == {"bert_f1": 0.75}
    assert memory_nlp.bert_score_metrics("prediction two", "gold two") == {"bert_f1": 0.75}

    assert _FakeBERTScorer.initializations == 1
    assert _FakeBERTScorer.calls == [
        (["gold one"], ["prediction one"], False),
        (["gold two"], ["prediction two"], False),
    ]
