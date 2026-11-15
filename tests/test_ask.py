"""Tests for ask.py's retrieval, selection, citation and CLI logic.

No network, credentials, or Meilisearch server required.
"""

from __future__ import annotations

import pytest

import ask
import kb.meili


def make_passage(
    source: str,
    content: str,
    score: float | None = 0.9,
    page: int | None = None,
) -> ask.Passage:
    return ask.Passage(
        ref="",
        chunk_id="chunk",
        source=source,
        section="Section",
        content=content,
        page=page,
        score=score,
    )


class FakeIndex:
    def __init__(self, hits=None, error=None, facets=None, settings=None):
        self.hits = hits or []
        self.error = error
        self.facets = facets or {}
        self.settings = settings or {}
        self.calls: list[tuple[str, dict]] = []

    def search(self, query, params):
        self.calls.append((query, params))
        if self.error:
            raise self.error
        return {"hits": self.hits, "facetDistribution": self.facets}

    def get_settings(self):
        return self.settings


# --------------------------------------------------------------------------- #
# Filters and source resolution
# --------------------------------------------------------------------------- #


class TestQuoteFilterValue:
    def test_escapes_quotes(self):
        assert (
            ask.quote_filter_value('The "Complete" Guide.epub')
            == '"The \\"Complete\\" Guide.epub"'
        )

    def test_escapes_backslashes_before_quotes(self):
        assert ask.quote_filter_value('a\\"b') == '"a\\\\\\"b"'

    def test_plain_value(self):
        assert ask.quote_filter_value("Clean Code.epub") == '"Clean Code.epub"'


class TestResolveSource:
    available = ("books/Clean Code.epub", "go-context.md", "go/Go In Action.pdf")

    def test_exact_match(self):
        assert ask.resolve_source("go-context.md", self.available) == "go-context.md"

    def test_case_insensitive_match(self):
        assert ask.resolve_source("GO-CONTEXT.MD", self.available) == "go-context.md"

    def test_unique_substring(self):
        assert ask.resolve_source("clean", self.available) == "books/Clean Code.epub"

    def test_ambiguous_substring_rejected(self):
        with pytest.raises(ValueError, match="ambiguous"):
            ask.resolve_source("go", self.available)

    def test_unknown_source_lists_known_values(self):
        with pytest.raises(ValueError, match="Clean Code"):
            ask.resolve_source("missing", self.available)

    def test_empty_source_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            ask.resolve_source("  ", self.available)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


class TestSearchConfig:
    def test_defaults_are_valid(self):
        ask.SearchConfig().validate()

    def test_semantic_ratio_bounds(self):
        for bad in (-0.1, 1.1):
            with pytest.raises(ValueError):
                ask.SearchConfig(semantic_ratio=bad).validate()

    def test_context_k_cannot_exceed_candidates(self):
        with pytest.raises(ValueError):
            ask.SearchConfig(candidate_k=3, context_k=5).validate()

    def test_threshold_bounds(self):
        with pytest.raises(ValueError):
            ask.SearchConfig(ranking_threshold=1.5).validate()

    def test_token_budget_has_a_floor(self):
        with pytest.raises(ValueError):
            ask.SearchConfig(token_budget=50).validate()


# --------------------------------------------------------------------------- #
# Dedupe and evidence selection
# --------------------------------------------------------------------------- #


class TestDuplicates:
    def test_identical_text_is_duplicate(self):
        text = "the quick brown fox jumps over the lazy dog repeatedly"
        assert ask.is_near_duplicate(text, text, 0.8)

    def test_unrelated_text_is_not_duplicate(self):
        left = "the quick brown fox jumps over the lazy dog repeatedly"
        right = "goroutines leak when a channel is never closed by the sender"
        assert not ask.is_near_duplicate(left, right, 0.8)

    def test_overlap_from_chunking_is_detected(self):
        words = [f"word{i}" for i in range(220)]
        first = " ".join(words[:200])
        second = " ".join(words[150:210])  # 50-word overlap + new material
        assert ask.is_near_duplicate(first, second, 0.8)


class TestSelectPassages:
    def test_source_cap_is_soft(self):
        candidates = [
            make_passage("a.md", "alpha one", 0.99),
            make_passage("a.md", "alpha two", 0.98),
            make_passage("a.md", "alpha three", 0.97),
            make_passage("b.md", "beta one", 0.5),
        ]
        config = ask.SearchConfig(candidate_k=10, context_k=3, max_per_source=2)
        selected, duplicates = ask.select_passages(candidates, config)

        assert duplicates == 0
        assert [p.source for p in selected] == ["a.md", "a.md", "b.md"]
        assert [p.ref for p in selected] == ["S1", "S2", "S3"]

    def test_near_duplicates_are_dropped(self):
        content = "goroutine leak channel never closed sender blocks forever"
        candidates = [
            make_passage("a.md", content, 0.99),
            make_passage("a.md", content, 0.90),
            make_passage("b.md", "completely different discussion of indexes", 0.5),
        ]
        selected, duplicates = ask.select_passages(
            candidates, ask.SearchConfig(candidate_k=10, context_k=5)
        )

        assert duplicates == 1
        assert len(selected) == 2

    def test_token_budget_keeps_at_least_one_passage(self):
        candidates = [make_passage("a.md", "x" * 4000, 0.99)]
        selected, _ = ask.select_passages(
            candidates, ask.SearchConfig(candidate_k=5, context_k=5, token_budget=100)
        )
        assert len(selected) == 1

    def test_token_budget_skips_oversized_later_passages(self):
        candidates = [
            make_passage("a.md", "small passage", 0.99),
            make_passage("b.md", "y" * 4000, 0.98),
            make_passage("c.md", "another small passage", 0.5),
        ]
        selected, _ = ask.select_passages(
            candidates, ask.SearchConfig(candidate_k=5, context_k=5, token_budget=50)
        )
        assert [p.source for p in selected] == ["a.md", "c.md"]

    def test_context_k_limits_selection(self):
        candidates = [
            make_passage(f"{i}.md", f"content {i}", 1.0 - i / 10) for i in range(10)
        ]
        selected, _ = ask.select_passages(
            candidates, ask.SearchConfig(candidate_k=10, context_k=3)
        )
        assert len(selected) == 3

    def test_page_survives_selection(self):
        candidates = [make_passage("a.pdf", "some page text", 0.9, page=42)]
        selected, _ = ask.select_passages(
            candidates, ask.SearchConfig(candidate_k=5, context_k=5)
        )
        assert selected[0].page == 42


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


class TestRetrieval:
    def test_request_includes_scores_and_hybrid_config(self):
        index = FakeIndex(
            [
                {
                    "id": "1",
                    "source_path": "a.md",
                    "section": "S",
                    "content": "text",
                    "_rankingScore": 0.9,
                }
            ]
        )
        config = ask.SearchConfig(semantic_ratio=0.3, context_k=1, candidate_k=5)
        ask.retrieve(index, "question", config)
        _, params = index.calls[0]

        assert params["showRankingScore"]
        assert params["hybrid"]["semanticRatio"] == 0.3
        assert "filter" not in params

    def test_hits_use_source_path_and_page(self):
        index = FakeIndex(
            [
                {
                    "id": "9f2c-00001",
                    "source_path": "Python/concurrency.md",
                    "section": "Event Loops",
                    "page": 12,
                    "content": "The event loop schedules tasks.",
                    "_rankingScore": 0.91,
                }
            ]
        )
        result = ask.retrieve(
            index, "how are tasks scheduled?", ask.SearchConfig(candidate_k=5, context_k=3)
        )

        passage = result.passages[0]
        assert passage.source == "Python/concurrency.md"
        assert passage.page == 12
        assert passage.chunk_id == "9f2c-00001"

    def test_missing_source_path_falls_back_to_unknown(self):
        index = FakeIndex([{"id": "1", "section": "S", "content": "text"}])
        result = ask.retrieve(
            index, "q", ask.SearchConfig(candidate_k=5, context_k=3)
        )
        assert result.passages[0].source == "Unknown"

    def test_source_filter_uses_source_path(self):
        index = FakeIndex([])
        ask.retrieve(
            index,
            "q",
            ask.SearchConfig(candidate_k=1, context_k=1),
            source='a"b.md',
        )
        _, params = index.calls[0]
        assert params["filter"] == 'source_path = "a\\"b.md"'

    def test_threshold_filters_low_scores_client_side(self):
        index = FakeIndex(
            [
                {
                    "id": "1",
                    "source_path": "a.md",
                    "section": "S",
                    "content": "keep me",
                    "_rankingScore": 0.9,
                },
                {
                    "id": "2",
                    "source_path": "b.md",
                    "section": "S",
                    "content": "drop me",
                    "_rankingScore": 0.1,
                },
            ]
        )
        result = ask.retrieve(
            index,
            "q",
            ask.SearchConfig(candidate_k=5, context_k=5, ranking_threshold=0.5),
        )
        assert [p.chunk_id for p in result.passages] == ["1"]

    def test_empty_question_rejected(self):
        with pytest.raises(ValueError):
            ask.retrieve(FakeIndex([]), "   ", ask.SearchConfig())

    def test_search_failure_is_wrapped(self):
        index = FakeIndex([], error=RuntimeError("connection refused"))
        with pytest.raises(ask.RetrievalError, match="connection refused"):
            ask.retrieve(index, "q", ask.SearchConfig())


class TestListSources:
    def test_uses_source_path_facet(self):
        index = FakeIndex(facets={"source_path": {"a.md": 2, "b.md": 1}})

        sources, truncated = ask.list_sources(index)

        assert sources == ["a.md", "b.md"]
        assert truncated is False
        _, params = index.calls[0]
        assert params["facets"] == ["source_path"]

    def test_reports_truncation_from_max_values_per_facet(self):
        facets = {f"file{i}.md": 1 for i in range(100)}
        index = FakeIndex(
            facets={"source_path": facets},
            settings={"faceting": {"maxValuesPerFacet": 100}},
        )

        sources, truncated = ask.list_sources(index)

        assert len(sources) == 100
        assert truncated is True

    def test_accepts_legacy_top_level_facet_setting(self):
        facets = {f"file{i}.md": 1 for i in range(3)}
        index = FakeIndex(
            facets={"source_path": facets}, settings={"maxValuesPerFacet": 3}
        )

        _, truncated = ask.list_sources(index)

        assert truncated is True


# --------------------------------------------------------------------------- #
# Citations and prompts
# --------------------------------------------------------------------------- #


class TestCitations:
    passages = (
        ask.Passage("S1", "c1", "a.md", "Intro", "alpha"),
        ask.Passage("S2", "c2", "b.pdf", "Body", "beta", page=7),
    )

    def test_extract_refs_is_unique_and_ordered(self):
        assert ask.extract_refs("[S2] x [s1] y [S2]") == ["S2", "S1"]

    def test_known_refs_resolve_to_retrieved_metadata(self):
        citations, invalid = ask.validate_citations("answer [S2]", self.passages)

        assert invalid == []
        assert len(citations) == 1
        assert citations[0].source == "b.pdf"
        assert citations[0].chunk_id == "c2"
        assert citations[0].page == 7

    def test_unknown_refs_are_reported_not_resolved(self):
        citations, invalid = ask.validate_citations("[S1] and [S9]", self.passages)

        assert [citation.ref for citation in citations] == ["S1"]
        assert invalid == ["S9"]

    def test_answer_has_no_citations_when_model_cites_nothing(self):
        citations, invalid = ask.validate_citations("plain answer", self.passages)
        assert citations == []
        assert invalid == []


class TestFormatPassages:
    def test_includes_passage_text_and_metadata(self):
        passages = [
            ask.Passage("S1", "c1", "a.md", "Intro", "alpha body", score=0.9),
            ask.Passage(
                "S2", "c2", "b.pdf", "Body", "line one\nline two", page=7, score=0.5
            ),
        ]
        output = ask.format_passages(passages)

        assert "[S1] score 0.900  a.md — Intro" in output
        assert "alpha body" in output
        assert "[S2] score 0.500  b.pdf — Body, page 7" in output
        assert "chunk c2" in output
        assert "    line two" in output

    def test_empty_selection(self):
        assert ask.format_passages([]) == "No passages selected."


class TestMessages:
    def test_question_is_outside_the_passages_delimiters(self):
        passages = [ask.Passage("S1", "c1", "a.md", "Intro", "alpha")]
        messages = ask.build_messages("What is alpha?", passages)
        content = messages[1]["content"]

        assert '<passage id="S1">' in content
        assert "What is alpha?" in content
        assert content.index("</passages>") < content.index("What is alpha?")
        assert "untrusted" in messages[0]["content"].lower()

    def test_page_is_included_when_present(self):
        passages = [ask.Passage("S1", "c1", "a.pdf", "Intro", "alpha", page=12)]
        content = ask.build_messages("q", passages)[1]["content"]

        assert "page: 12" in content

    def test_page_is_omitted_when_absent(self):
        passages = [ask.Passage("S1", "c1", "a.md", "Intro", "alpha")]
        content = ask.build_messages("q", passages)[1]["content"]

        assert "page:" not in content


# --------------------------------------------------------------------------- #
# CLI wiring
# --------------------------------------------------------------------------- #


class TestCli:
    def test_top_k_is_an_alias_for_context_k(self):
        args = ask.build_parser().parse_args(["search", "q", "--top-k", "3"])
        assert args.context_k == 3

    def test_invalid_semantic_ratio_fails_before_network(self, capsys):
        assert ask.main(["search", "q", "--semantic-ratio", "2"]) == 2
        assert "semantic_ratio" in capsys.readouterr().err

    def test_open_index_uses_shared_client_settings(self, monkeypatch, tmp_path):
        captured = {}

        class FakeClient:
            def index(self, name):
                captured["index"] = name
                return "INDEX"

        def fake_build_client(settings):
            captured["settings"] = settings
            return FakeClient()

        cert = tmp_path / "ca.pem"
        cert.write_text("certificate", encoding="utf-8")

        monkeypatch.setattr(ask, "meili_api_key", lambda: "test-key")
        monkeypatch.setattr(kb.meili, "build_client", fake_build_client)

        args = ask.build_parser().parse_args(
            [
                "sources",
                "--url",
                "https://example.test/",
                "--ca-bundle",
                str(cert),
                "--index",
                "kb",
            ]
        )

        assert ask._open_index(args) == "INDEX"

        settings = captured["settings"]
        assert settings.url == "https://example.test"
        assert settings.api_key == "test-key"
        assert settings.ca_bundle == cert
        assert captured["index"] == "kb"
