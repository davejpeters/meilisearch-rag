"""Score retrieval against a JSONL case file.

This module does not talk to Meilisearch or an LLM. Callers pass the ranked
hits they already retrieved.

Case file
---------
One JSON object per line. Blank lines are ignored.

.. code-block:: json

    {"query": "…", "expected_sources": ["books/Clean Code.epub"], "expected_chunk_ids": ["abc-00007"], "source": "optional filter"}

``query`` is required. A case must set ``expected_sources``,
``expected_chunk_ids``, or both. ``source`` is an optional filter the caller
resolves the same way ``ask --source`` does. Unknown keys are an error.

Relevance is binary.

* A source label with no ``/`` matches a hit whose path equals the label, or
  whose path ends with the label. Write a filename, not an extension:
  ``epub`` matches every EPUB path.
* A source label that contains ``/`` matches only an equal path.
* A chunk label matches only an equal chunk id.
* A hit is credited to one label (exact match first, then file order). Do not
  put overlapping labels in the same case; the second one will not be found.

Metrics
-------
``recall@k`` is the fraction of labels present in the top ``k`` unique hits.
``MRR`` is ``1 / rank`` of the first relevant hit, else 0. It is not cut off
by ``k``. ``nDCG@k`` uses binary gains, a log2 discount, and the ideal
ranking of the label set. A repeated hit of the same label counts once.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

_CASE_KEYS = frozenset({"query", "expected_sources", "expected_chunk_ids", "source"})


class EvalError(ValueError):
    """A case file is missing, empty, or malformed."""


@dataclass(frozen=True)
class EvalCase:
    """One labelled query."""

    query: str
    expected_sources: tuple[str, ...]
    expected_chunk_ids: tuple[str, ...]
    source: str | None
    line: int


@dataclass(frozen=True)
class Metrics:
    """recall@k, MRR, and nDCG@k for one ranked list."""

    recall: float
    mrr: float
    ndcg: float

    def to_dict(self) -> dict[str, float]:
        return {"recall": self.recall, "mrr": self.mrr, "ndcg": self.ndcg}


@dataclass(frozen=True)
class CaseScore:
    """Retrieval and selection scores for one case.

    ``retrieval`` is the raw hit list. ``selected`` is the list that would be
    sent to a model. When a case sets both label kinds, each summary is the
    unweighted mean of those two judgments. ``by_label`` keeps them separate.
    """

    query: str
    source: str | None
    retrieval: Metrics
    selected: Metrics
    by_label: dict[str, dict[str, Metrics]]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "source": self.source,
            "retrieval": self.retrieval.to_dict(),
            "selected": self.selected.to_dict(),
            "by_label": {
                name: {
                    "retrieval": groups["retrieval"].to_dict(),
                    "selected": groups["selected"].to_dict(),
                }
                for name, groups in self.by_label.items()
            },
        }


def load_cases(path: Path | str) -> list[EvalCase]:
    """Read a JSONL case file. Raise ``EvalError`` if it cannot be scored."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvalError(f"cannot read cases: {exc}") from exc
    except UnicodeError as exc:
        raise EvalError(f"{file}: not valid UTF-8") from exc

    cases: list[EvalCase] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EvalError(f"{file}:{line_number}: invalid JSON: {exc.msg}") from exc
        cases.append(_parse_case(payload, file, line_number))
    if not cases:
        raise EvalError(f"{file}: no cases")
    return cases


def source_matches(source_path: str, label: str) -> bool:
    """Return whether ``source_path`` satisfies a source label."""
    if source_path == label:
        return True
    return "/" not in label and source_path.endswith(label)


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Fraction of ``relevant_ids`` present in the first ``k`` unique hits."""
    _validate(ranked_ids, relevant_ids, k)
    relevant = set(relevant_ids)
    top = _unique(ranked_ids)[:k]
    found = sum(1 for item in relevant if item in top)
    return found / len(relevant)


def reciprocal_rank(
    ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int
) -> float:
    """``1 / rank`` of the first relevant hit, else 0.

    ``k`` is accepted so every metric has the same shape. It does not cut MRR
    off: a hit past ``k`` is still the first relevant hit.
    """
    _validate(ranked_ids, relevant_ids, k)
    relevant = set(relevant_ids)
    for rank, item in enumerate(_unique(ranked_ids), start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Binary nDCG@k. A repeated id counts once, so the score cannot exceed 1."""
    _validate(ranked_ids, relevant_ids, k)
    relevant = set(relevant_ids)
    ranked = _unique(ranked_ids)[:k]
    dcg = sum(
        1.0 / math.log2(index + 2) for index, item in enumerate(ranked) if item in relevant
    )
    ideal = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def score_case(
    case: EvalCase,
    retrieved: Sequence[tuple[str, str]],
    selected: Sequence[tuple[str, str]],
    k: int,
) -> CaseScore:
    """Score raw hits and selected passages for one case.

    Each item is ``(source_path, chunk_id)``, in the order to be judged.
    """
    by_label: dict[str, dict[str, Metrics]] = {}
    if case.expected_sources:
        by_label["sources"] = {
            "retrieval": _label_metrics(
                [item[0] for item in retrieved], case.expected_sources, source_matches, k
            ),
            "selected": _label_metrics(
                [item[0] for item in selected], case.expected_sources, source_matches, k
            ),
        }
    if case.expected_chunk_ids:
        by_label["chunks"] = {
            "retrieval": _label_metrics(
                [item[1] for item in retrieved],
                case.expected_chunk_ids,
                _exact,
                k,
            ),
            "selected": _label_metrics(
                [item[1] for item in selected],
                case.expected_chunk_ids,
                _exact,
                k,
            ),
        }
    return CaseScore(
        query=case.query,
        source=case.source,
        retrieval=_mean([groups["retrieval"] for groups in by_label.values()]),
        selected=_mean([groups["selected"] for groups in by_label.values()]),
        by_label=by_label,
    )


def mean_metrics(groups: Sequence[Metrics]) -> Metrics:
    """Unweighted mean. Used for cases with two label kinds, and for the aggregate."""
    return _mean(groups)


def _label_metrics(values, labels, match, k: int) -> Metrics:
    ranked = [_credited_label(value, labels, match) for value in values]
    return Metrics(
        recall_at_k(ranked, labels, k),
        reciprocal_rank(ranked, labels, k),
        ndcg_at_k(ranked, labels, k),
    )


def _credited_label(value: str, labels: Sequence[str], match) -> str:
    """One hit, one id. Exact equality wins over a suffix match."""
    for label in labels:
        if value == label:
            return label
    for label in labels:
        if match(value, label):
            return label
    return value


def _exact(value: str, label: str) -> bool:
    return value == label


def _mean(groups: Sequence[Metrics]) -> Metrics:
    count = len(groups)
    if count == 0:
        raise ValueError("no metric groups")
    return Metrics(
        recall=sum(group.recall for group in groups) / count,
        mrr=sum(group.mrr for group in groups) / count,
        ndcg=sum(group.ndcg for group in groups) / count,
    )


def _unique(ranked_ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in ranked_ids:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def _validate(ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1")
    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")
    del ranked_ids


def _parse_case(payload: object, file: Path, line_number: int) -> EvalCase:
    where = f"{file}:{line_number}"
    if not isinstance(payload, dict):
        raise EvalError(f"{where}: case must be a JSON object")
    unknown = set(payload) - _CASE_KEYS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise EvalError(f"{where}: unknown keys: {names}")

    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        raise EvalError(f"{where}: query must be a non-empty string")

    sources = _labels(payload, "expected_sources", where)
    chunks = _labels(payload, "expected_chunk_ids", where)
    if not sources and not chunks:
        raise EvalError(f"{where}: set expected_sources, expected_chunk_ids, or both")

    source = payload.get("source")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise EvalError(f"{where}: source must be a non-empty string")

    return EvalCase(
        query=query.strip(),
        expected_sources=sources,
        expected_chunk_ids=chunks,
        source=source.strip() if isinstance(source, str) else None,
        line=line_number,
    )


def _labels(payload: dict, key: str, where: str) -> tuple[str, ...]:
    if key not in payload or payload[key] is None:
        return ()
    value = payload[key]
    if isinstance(value, str) or not isinstance(value, list) or not value:
        raise EvalError(f"{where}: {key} must be a non-empty list of strings")
    labels: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise EvalError(f"{where}: {key} must be a non-empty list of strings")
        label = item.strip()
        if label in labels:
            raise EvalError(f"{where}: duplicate label in {key}: {label}")
        labels.append(label)
    return tuple(labels)
