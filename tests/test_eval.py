"""Retrieval-eval metrics and CLI wiring. No network and no LLM."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import ask
from kb.eval import (
    EvalCase,
    EvalError,
    load_cases,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    score_case,
    source_matches,
)


def test_perfect_ranking():
    ranked = ["a", "b"]
    relevant = ["a"]

    assert recall_at_k(ranked, relevant, 2) == 1.0
    assert reciprocal_rank(ranked, relevant, 2) == 1.0
    assert ndcg_at_k(ranked, relevant, 2) == 1.0


def test_relevant_hit_at_rank_2():
    ranked = ["miss", "hit"]
    relevant = ["hit"]

    assert recall_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, relevant, 2) == 1.0
    assert reciprocal_rank(ranked, relevant, 1) == 0.5
    assert ndcg_at_k(ranked, relevant, 2) == pytest.approx(1 / math.log2(3))


def test_no_hit():
    ranked = ["x", "y"]
    relevant = ["a"]

    assert recall_at_k(ranked, relevant, 2) == 0.0
    assert reciprocal_rank(ranked, relevant, 2) == 0.0
    assert ndcg_at_k(ranked, relevant, 2) == 0.0


def test_empty_ranking_is_a_miss():
    assert recall_at_k([], ["a"], 5) == 0.0
    assert reciprocal_rank([], ["a"], 5) == 0.0
    assert ndcg_at_k([], ["a"], 5) == 0.0


def test_mrr_is_not_cut_off_by_k():
    assert reciprocal_rank(["x", "y", "hit"], ["hit"], 1) == pytest.approx(1 / 3)


def test_repeated_hit_does_not_inflate_ndcg():
    assert ndcg_at_k(["a", "a"], ["a"], 2) == 1.0


def test_k_must_be_positive():
    with pytest.raises(ValueError, match="k must be at least 1"):
        recall_at_k(["a"], ["a"], 0)


def test_source_suffix_matches_filename_not_a_different_path():
    assert source_matches("books/Clean Code.epub", "Clean Code.epub")
    assert not source_matches("books/Other.epub", "Clean Code.epub")
    assert not source_matches("other/Clean Code.epub", "books/Clean Code.epub")
    assert source_matches("books/Clean Code.epub", "books/Clean Code.epub")


def test_source_suffix_and_chunk_id_are_scored_separately():
    case = EvalCase(
        query="schedule",
        expected_sources=("Clean Code.epub",),
        expected_chunk_ids=("abc-00007",),
        source=None,
        line=1,
    )
    retrieved = [
        ("notes.md", "abc-00008"),
        ("books/Clean Code.epub", "abc-00007"),
    ]
    selected = retrieved[:1]

    score = score_case(case, retrieved, selected, k=2)

    assert score.by_label["sources"]["retrieval"].recall == 1.0
    assert score.by_label["sources"]["retrieval"].mrr == 0.5
    assert score.by_label["chunks"]["retrieval"].mrr == 0.5
    assert score.by_label["chunks"]["selected"].recall == 0.0
    assert score.retrieval.recall == 1.0
    assert score.selected.recall == 0.0


def test_exact_source_label_beats_an_earlier_suffix():
    case = EvalCase("q", ("Code.epub", "books/Clean Code.epub"), (), None, 1)
    retrieved = [("books/Clean Code.epub", "c1")]

    score = score_case(case, retrieved, retrieved, k=1)

    assert score.by_label["sources"]["retrieval"].recall == 0.5


def _write_cases(path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_cases_skips_blank_lines(tmp_path):
    path = tmp_path / "cases.jsonl"
    _write_cases(
        path,
        [
            "",
            json.dumps({"query": "q", "expected_sources": ["a.md"]}),
            "",
        ],
    )

    cases = load_cases(path)

    assert len(cases) == 1
    assert cases[0].query == "q"
    assert cases[0].line == 2


def test_empty_file_is_an_error(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n\n", encoding="utf-8")

    with pytest.raises(EvalError, match="no cases"):
        load_cases(path)


def test_malformed_line_names_the_line(tmp_path):
    path = tmp_path / "cases.jsonl"
    _write_cases(path, ["{", json.dumps({"query": "q", "expected_sources": ["a.md"]})])

    with pytest.raises(EvalError, match=r":1: invalid JSON"):
        load_cases(path)


def test_unknown_key_is_an_error(tmp_path):
    path = tmp_path / "cases.jsonl"
    _write_cases(path, [json.dumps({"query": "q", "expected_sources": ["a.md"], "nope": 1})])

    with pytest.raises(EvalError, match="unknown keys: nope"):
        load_cases(path)


def test_case_requires_a_label(tmp_path):
    path = tmp_path / "cases.jsonl"
    _write_cases(path, [json.dumps({"query": "q"})])

    with pytest.raises(EvalError, match="expected_sources"):
        load_cases(path)


def test_committed_examples_parse():
    cases = load_cases(Path(__file__).parent.parent / "eval" / "cases.jsonl")

    assert len(cases) == 3
    assert all(case.query for case in cases)
    assert all(case.expected_sources or case.expected_chunk_ids for case in cases)


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(EvalError, match="cannot read cases"):
        load_cases(tmp_path / "missing.jsonl")


class FakeIndex:
    def __init__(self, hits=None, facets=None, settings=None):
        self.hits = hits or []
        self.facets = facets or {}
        self.settings = settings or {"faceting": {"maxValuesPerFacet": 1000}}
        self.calls: list[tuple[str, dict]] = []

    def search(self, query, params):
        self.calls.append((query, params))
        return {"hits": self.hits, "facetDistribution": self.facets}

    def get_settings(self):
        return self.settings


def test_eval_json_scores_raw_hits_and_does_not_call_openai(monkeypatch, tmp_path, capsys):
    path = tmp_path / "cases.jsonl"
    _write_cases(path, [json.dumps({"query": "schedule", "expected_chunk_ids": ["c1"]})])
    index = FakeIndex(
        hits=[
            {
                "id": "c1",
                "source_path": "a.md",
                "section": "S",
                "content": "tasks are scheduled by the loop",
                "_rankingScore": 0.9,
            }
        ]
    )

    def forbid_openai():
        raise AssertionError("eval must not load an OpenAI key")

    monkeypatch.setattr(ask, "_open_index", lambda args: index)
    monkeypatch.setattr(ask, "openai_api_key", forbid_openai)

    code = ask.main(
        ["eval", "--cases", str(path), "--json", "--candidate-k", "5", "--context-k", "2"]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["aggregate"]["retrieval"]["recall"] == 1.0
    assert payload["aggregate"]["selected"]["recall"] == 1.0
    assert payload["k"] == 5
    assert "mrr" in payload["aggregate"]["retrieval"]
    assert "ndcg" in payload["aggregate"]["retrieval"]


def test_eval_rejects_an_empty_file_before_opening_the_index(monkeypatch, tmp_path, capsys):
    path = tmp_path / "cases.jsonl"
    path.write_text("", encoding="utf-8")

    def forbid_index(args):
        raise AssertionError("empty file must fail before the index is opened")

    monkeypatch.setattr(ask, "_open_index", forbid_index)

    assert ask.main(["eval", "--cases", str(path)]) == 2
    assert "no cases" in capsys.readouterr().err


def test_case_source_overrides_the_command_filter(monkeypatch, tmp_path, capsys):
    path = tmp_path / "cases.jsonl"
    _write_cases(
        path,
        [
            json.dumps(
                {
                    "query": "cancel",
                    "expected_sources": ["go/context.md"],
                    "source": "go/context.md",
                }
            )
        ],
    )
    index = FakeIndex(
        hits=[
            {
                "id": "c1",
                "source_path": "go/context.md",
                "section": "S",
                "content": "cancellation",
                "_rankingScore": 0.8,
            }
        ],
        facets={"source_path": {"go/context.md": 2, "python/concurrency.md": 3}},
    )
    monkeypatch.setattr(ask, "_open_index", lambda args: index)

    code = ask.main(
        [
            "eval",
            "--cases",
            str(path),
            "--source",
            "python/concurrency.md",
            "--candidate-k",
            "5",
            "--context-k",
            "2",
        ]
    )

    assert code == 0
    query_calls = [params for query, params in index.calls if query == "cancel"]
    assert len(query_calls) == 1
    assert 'source_path = "go/context.md"' in query_calls[0]["filter"]
    assert "concurrency" not in query_calls[0]["filter"]
    assert "retrieval" in capsys.readouterr().out


def test_retrieve_keeps_server_order_before_selection():
    index = FakeIndex(
        hits=[
            {
                "id": "low",
                "source_path": "a.md",
                "section": "S",
                "content": "alpha words that are not shared with the other hit",
                "_rankingScore": 0.2,
            },
            {
                "id": "high",
                "source_path": "b.md",
                "section": "S",
                "content": "beta words that stand completely apart from alpha",
                "_rankingScore": 0.9,
            },
        ]
    )

    result = ask.retrieve(index, "q", ask.SearchConfig(candidate_k=5, context_k=2))

    assert [passage.chunk_id for passage in result.candidates] == ["low", "high"]
    assert [passage.chunk_id for passage in result.passages] == ["high", "low"]
    assert "candidates" not in result.to_dict()
