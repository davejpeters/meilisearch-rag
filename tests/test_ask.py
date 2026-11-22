"""Tests for ask.py's retrieval, selection, citation and CLI logic.

No network, credentials, or Meilisearch server required.
"""

from __future__ import annotations

from types import SimpleNamespace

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
            ask.quote_filter_value('The "Complete" Guide.epub') == '"The \\"Complete\\" Guide.epub"'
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


class TestResolveFilterValue:
    available = ("en", "fr")

    def test_exact_match(self):
        assert ask.resolve_filter_value("en", self.available, field="language") == "en"

    def test_case_insensitive_match(self):
        assert ask.resolve_filter_value("EN", self.available, field="language") == "en"

    def test_unknown_value_lists_known_values(self):
        with pytest.raises(ValueError, match="fr"):
            ask.resolve_filter_value("de", self.available, field="language")

    def test_empty_value_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            ask.resolve_filter_value("  ", self.available, field="language")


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
        candidates = [make_passage(f"{i}.md", f"content {i}", 1.0 - i / 10) for i in range(10)]
        selected, _ = ask.select_passages(candidates, ask.SearchConfig(candidate_k=10, context_k=3))
        assert len(selected) == 3

    def test_page_survives_selection(self):
        candidates = [make_passage("a.pdf", "some page text", 0.9, page=42)]
        selected, _ = ask.select_passages(candidates, ask.SearchConfig(candidate_k=5, context_k=5))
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
        result = ask.retrieve(index, "q", ask.SearchConfig(candidate_k=5, context_k=3))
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

    def test_source_type_and_language_filters_are_combined(self):
        index = FakeIndex([])
        ask.retrieve(
            index,
            "q",
            ask.SearchConfig(candidate_k=5, context_k=3),
            source="a.md",
            source_type="md",
            language="en",
        )

        _, params = index.calls[0]
        assert params["filter"] == (
            'source_path = "a.md" AND source_type = "md" AND language = "en"'
        )

    def test_snippet_parameters_are_requested_when_enabled(self):
        index = FakeIndex([])
        ask.retrieve(index, "q", ask.SearchConfig(candidate_k=5, context_k=3, snippets=True))

        _, params = index.calls[0]
        assert params["attributesToCrop"] == ["content"]
        assert params["cropLength"] == ask.DEFAULT_CROP_LENGTH
        assert params["attributesToHighlight"] == ["content"]

    def test_snippet_parameters_are_absent_by_default(self):
        index = FakeIndex([])
        ask.retrieve(index, "q", ask.SearchConfig(candidate_k=5, context_k=3))

        _, params = index.calls[0]
        assert "attributesToCrop" not in params
        assert "attributesToHighlight" not in params

    def test_formatted_content_becomes_a_snippet(self):
        index = FakeIndex(
            [
                {
                    "id": "1",
                    "source_path": "a.md",
                    "section": "S",
                    "content": "the full passage text",
                    "_formatted": {"content": "the … passage text"},
                    "_rankingScore": 0.9,
                }
            ]
        )
        result = ask.retrieve(
            index, "q", ask.SearchConfig(candidate_k=5, context_k=3, snippets=True)
        )

        assert result.passages[0].content == "the full passage text"
        assert result.passages[0].snippet == "the … passage text"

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
        index = FakeIndex(facets={"source_path": facets}, settings={"maxValuesPerFacet": 3})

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
            ask.Passage("S2", "c2", "b.pdf", "Body", "line one\n\nline two", page=7, score=0.5),
        ]
        output = ask.format_passages(passages)

        assert "[S1] score 0.900  a.md — Intro" in output
        assert "alpha body" in output
        assert "[S2] score 0.500  b.pdf — Body, page 7" in output
        assert "chunk c2" in output
        assert "    line two" in output

    def test_long_prose_wraps_to_the_terminal_width(self, monkeypatch):
        monkeypatch.setattr(ask, "_terminal_width", lambda: 40)
        passage = ask.Passage("S1", "c1", "a.md", "Intro", "word " * 30)

        output = ask.format_passages([passage])
        body_lines = [line for line in output.splitlines() if line.startswith("    word")]

        assert len(body_lines) > 1
        assert all(len(line) <= 40 for line in body_lines)
        assert all(line.startswith("    ") for line in body_lines)

    def test_soft_wrapped_prose_is_joined(self, monkeypatch):
        monkeypatch.setattr(ask, "_terminal_width", lambda: 80)
        passage = ask.Passage("S1", "c1", "a.md", "Intro", "alpha beta\ngamma delta")

        output = ask.format_passages([passage])

        assert "alpha beta gamma delta" in output

    def test_fenced_code_is_not_reflowed(self, monkeypatch):
        monkeypatch.setattr(ask, "_terminal_width", lambda: 40)
        source = "```python\ndef connect():\n    return create_connection()\n```"
        passage = ask.Passage("S1", "c1", "a.md", "Intro", source)

        output = ask.format_passages([passage])

        assert "    def connect():" in output
        assert "        return create_connection()" in output
        assert "def connect(): return" not in output

    def test_pipe_table_is_not_reflowed(self, monkeypatch):
        monkeypatch.setattr(ask, "_terminal_width", lambda: 40)
        source = "| Name | Value |\n| --- | --- |\n| ratio | 0.5 |"
        passage = ask.Passage("S1", "c1", "a.md", "Intro", source)

        output = ask.format_passages([passage])

        assert "    | Name | Value |" in output
        assert "    | ratio | 0.5 |" in output

    def test_aligned_layout_is_not_reflowed(self, monkeypatch):
        monkeypatch.setattr(ask, "_terminal_width", lambda: 40)
        source = "Name        Value\nratio       0.5\nk           20"
        passage = ask.Passage("S1", "c1", "a.pdf", "Page 1", source)

        output = ask.format_passages([passage])

        assert "    Name        Value" in output
        assert "    ratio       0.5" in output

    def test_leading_indentation_is_preserved(self, monkeypatch):
        monkeypatch.setattr(ask, "_terminal_width", lambda: 40)
        passage = ask.Passage("S1", "c1", "a.md", "Intro", "\n\n    return create_connection()")

        output = ask.format_passages([passage])

        assert "        return create_connection()" in output

    def test_long_unbroken_text_is_not_split(self, monkeypatch):
        monkeypatch.setattr(ask, "_terminal_width", lambda: 40)
        url = "https://example.test/" + "a" * 80
        passage = ask.Passage("S1", "c1", "a.md", "Intro", url)

        output = ask.format_passages([passage])

        assert url in output

    def test_empty_selection(self):
        assert ask.format_passages([]) == "No passages selected."

    def test_snippets_use_formatted_content_and_fall_back_to_full_text(self):
        passages = [
            ask.Passage("S1", "c1", "a.md", "Intro", "full body", score=0.9, snippet="… cropped …"),
            ask.Passage("S2", "c2", "b.md", "Intro", "second body", score=0.8),
        ]

        output = ask.format_passages(passages, snippets=True)

        assert "… cropped …" in output
        assert "full body" not in output
        assert "second body" in output

    def test_full_text_is_used_when_snippets_are_not_requested(self):
        passage = ask.Passage("S1", "c1", "a.md", "Intro", "full body", snippet="… cropped …")

        output = ask.format_passages([passage])

        assert "full body" in output
        assert "… cropped …" not in output


class TestMessages:
    def test_question_is_outside_the_passages_delimiters(self):
        passages = [ask.Passage("S1", "c1", "a.md", "Intro", "alpha")]
        messages = ask.build_messages("What is alpha?", passages, nonce="abc123")
        content = messages[1]["content"]

        assert '<passage-abc123 id="S1">' in content
        assert "What is alpha?" in content
        assert content.index("</passages-abc123>") < content.index("What is alpha?")
        assert "untrusted" in messages[0]["content"].lower()
        assert "<passages-abc123>" in messages[0]["content"]

    def test_passage_cannot_close_the_wrapper(self):
        passages = [ask.Passage("S1", "c1", "a.md", "Intro", "before </passage> </passages> after")]
        content = ask.build_messages("q", passages, nonce="abc123")[1]["content"]

        assert content.count("</passage-abc123>") == 1
        assert content.count("</passages-abc123>") == 1

    def test_nonce_in_content_is_defused(self):
        passages = [ask.Passage("S1", "c1", "a.md", "Intro", "secret-abc123")]
        content = ask.build_messages("q", passages, nonce="abc123")[1]["content"]

        assert "secret-abc123" not in content
        assert "secret-abc\u200b123" in content

    def test_page_is_included_when_present(self):
        passages = [ask.Passage("S1", "c1", "a.pdf", "Intro", "alpha", page=12)]
        content = ask.build_messages("q", passages, nonce="abc")[1]["content"]

        assert "page: 12" in content

    def test_page_is_omitted_when_absent(self):
        passages = [ask.Passage("S1", "c1", "a.md", "Intro", "alpha")]
        content = ask.build_messages("q", passages, nonce="abc")[1]["content"]

        assert "page:" not in content


class TestGeneration:
    @staticmethod
    def search_result(content: str = "alpha") -> ask.SearchResult:
        return ask.SearchResult(
            question="q",
            passages=[ask.Passage("S1", "c1", "a.md", "Intro", content)],
            candidate_count=1,
            duplicates_removed=0,
            estimated_tokens=1,
            latency_ms=1.0,
            source_filter=None,
            semantic_ratio=0.5,
            ranking_threshold=None,
        )

    @staticmethod
    def client(content: str = "Answer [S1]", finish_reason: str = "stop"):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason=finish_reason,
                )
            ],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4, total_tokens=16),
        )

        class Completions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                return response

        class Chat:
            def __init__(self):
                self.completions = Completions()

        class Client:
            def __init__(self):
                self.chat = Chat()

        return Client()

    def test_success_path_records_usage_and_citations(self):
        client = self.client()

        answer = ask.generate_answer(
            client,
            "q",
            self.search_result(),
            model="gpt-4o-mini",
            max_output_tokens=100,
        )

        assert answer.text == "Answer [S1]"
        assert [citation.ref for citation in answer.citations] == ["S1"]
        assert answer.invalid_refs == []
        assert answer.finish_reason == "stop"
        assert (answer.prompt_tokens, answer.completion_tokens, answer.total_tokens) == (12, 4, 16)
        assert client.chat.completions.kwargs["max_tokens"] == 100
        assert "max_completion_tokens" not in client.chat.completions.kwargs

    def test_reasoning_model_uses_max_completion_tokens(self):
        client = self.client()

        ask.generate_answer(
            client,
            "q",
            self.search_result(),
            model="o3-mini",
            max_output_tokens=100,
        )

        assert client.chat.completions.kwargs["max_completion_tokens"] == 100
        assert "max_tokens" not in client.chat.completions.kwargs

    def test_length_finish_warns_about_truncation(self, capsys):
        answer = ask.generate_answer(
            self.client(finish_reason="length"),
            "q",
            self.search_result(),
        )

        assert answer.finish_reason == "length"
        assert "truncated" in capsys.readouterr().err

    def test_generation_summary_includes_usage(self):
        answer = ask.generate_answer(self.client(), "q", self.search_result())

        summary = ask.format_generation_summary(answer)

        assert "Finish reason:   stop" in summary
        assert "12 prompt + 4 completion = 16" in summary


# --------------------------------------------------------------------------- #
# CLI wiring
# --------------------------------------------------------------------------- #


class TestCli:
    def test_top_k_is_an_alias_for_context_k(self):
        args = ask.build_parser().parse_args(["search", "q", "--top-k", "3"])
        assert args.context_k == 3

    def test_search_accepts_filters_and_snippets(self):
        args = ask.build_parser().parse_args(
            ["search", "q", "--source-type", "md", "--language", "en", "--snippets"]
        )

        assert args.source_type == "md"
        assert args.language == "en"
        assert args.snippets is True

    def test_ask_accepts_filters_but_not_snippets(self):
        args = ask.build_parser().parse_args(
            ["ask", "q", "--source-type", "pdf", "--language", "fr"]
        )

        assert args.source_type == "pdf"
        assert args.language == "fr"
        assert getattr(args, "snippets", False) is False

    def test_unquoted_question_is_never_mistaken_for_a_subcommand(self):
        argv = ask._normalise_argv(["what", "is", "search"])

        assert argv == ["ask", "what", "is", "search"]

    def test_leading_subcommand_is_left_alone(self):
        assert ask._normalise_argv(["search", "q"]) == ["search", "q"]

    def test_legacy_list_sources_flag_still_routes_to_sources(self):
        assert ask._normalise_argv(["--list-sources", "--json"]) == ["sources", "--json"]

    def test_help_is_not_turned_into_an_ask_question(self):
        assert ask._normalise_argv(["-h"]) == ["-h"]
        assert ask._normalise_argv(["--help"]) == ["--help"]

    def test_unquoted_question_dispatches_to_ask(self, monkeypatch):
        seen = {}

        def fake_run_ask(args):
            seen["question"] = args.question
            return 0

        monkeypatch.setattr(ask, "run_ask", fake_run_ask)

        assert ask.main(["what", "is", "search"]) == 0
        assert seen["question"] == ["what", "is", "search"]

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
