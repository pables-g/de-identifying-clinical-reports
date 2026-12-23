"""Shared evaluation for every model.

Each model hands over, per document, a list of character spans
``(start, end, label)`` on the original text, ``end`` exclusive. Nothing else.

Metrics
-------
strict
    Exact boundaries and type (MEDDOCAN subtrack 1).
span
    Exact boundaries, type ignored (MEDDOCAN subtrack 2, strict).
leak
    A gold entity *leaks* if any of its letters or digits is not covered by some
    predicted span, whatever the predicted type or boundaries. Masking "Juan" and
    "Pérez" separately still hides "Juan Pérez"; masking only "Juan" leaks it.
    Punctuation and whitespace are ignored: "670.97.10.26" with every number masked
    but the dots left visible reveals nothing. ``leak_free_docs`` is the share of
    documents with no leak at all.
char_recall, overmask
    Character-level coverage, also counted on letters and digits only: the share of
    PHI characters that get masked, and the share of non-PHI characters that get
    masked (the price paid in readability for chasing recall).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from .brat import Document, Entity, Span

Predictions = Mapping[str, Iterable[Span]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean(docs: list[Document], preds: Predictions) -> dict[str, set[Span]]:
    """Validate predictions and return them as sets. Missing documents count as empty."""
    by_id = {d.doc_id: d for d in docs}
    unknown = set(preds) - set(by_id)
    if unknown:
        raise ValueError(f"Predictions for {len(unknown)} unknown documents, e.g. {sorted(unknown)[:3]}")
    out = {}
    for doc_id, doc in by_id.items():
        spans = {(int(s), int(e), str(label)) for s, e, label in preds.get(doc_id, [])}
        bad = [sp for sp in spans if not 0 <= sp[0] < sp[1] <= len(doc.text)]
        if bad:
            raise ValueError(f"{doc_id}: spans outside the text, e.g. {bad[:3]}")
        out[doc_id] = spans
    return out


def _mask(n: int, spans: Iterable[Span]) -> bytearray:
    mask = bytearray(n)
    for s, e, _ in spans:
        mask[s:e] = b"\x01" * (e - s)
    return mask


def _leaks(text: str, pred_mask: bytearray, entity: Entity) -> bool:
    """True if a letter or digit of the entity is left uncovered."""
    return any(
        not pred_mask[i] and text[i].isalnum() for i in range(entity.start, entity.end)
    )


def _prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _doc_counts(docs: list[Document], preds: Predictions) -> list[Counter]:
    """Raw counts per document. They add up, so any set of documents can be scored from them."""
    preds = _clean(docs, preds)
    out = []
    for doc in docs:
        c = Counter(docs=1)
        gold, pred = set(doc.spans), preds[doc.doc_id]
        c["gold"] += len(gold)
        c["pred"] += len(pred)
        c["tp"] += len(gold & pred)

        gold_untyped = {(s, e) for s, e, _ in gold}
        pred_untyped = {(s, e) for s, e, _ in pred}
        c["gold_untyped"] += len(gold_untyped)
        c["pred_untyped"] += len(pred_untyped)
        c["tp_untyped"] += len(gold_untyped & pred_untyped)

        pred_mask = _mask(len(doc.text), pred)
        gold_mask = _mask(len(doc.text), gold)
        doc_leaks = sum(_leaks(doc.text, pred_mask, e) for e in doc.entities)
        c["leaked"] += doc_leaks
        c["entities"] += len(doc.entities)
        c["leak_free_docs"] += doc_leaks == 0

        for i, ch in enumerate(doc.text):
            if not ch.isalnum():
                continue
            if gold_mask[i]:
                c["phi_chars"] += 1
                c["phi_covered"] += pred_mask[i]
            else:
                c["other_chars"] += 1
                c["other_masked"] += pred_mask[i]
        out.append(c)
    return out


def _summary(c: Mapping[str, int]) -> dict:
    """Metrics from summed counts."""
    sp, sr, sf = _prf(c["tp"], c["pred"], c["gold"])
    up, ur, uf = _prf(c["tp_untyped"], c["pred_untyped"], c["gold_untyped"])
    return {
        "n_docs": int(c["docs"]),
        "n_gold": c["gold"],
        "n_pred": c["pred"],
        "strict_precision": sp,
        "strict_recall": sr,
        "strict_f1": sf,
        "span_precision": up,
        "span_recall": ur,
        "span_f1": uf,
        "leaked_entities": c["leaked"],
        "leak_rate": c["leaked"] / c["entities"] if c["entities"] else 0.0,
        "leak_free_docs": c["leak_free_docs"] / c["docs"] if c["docs"] else 0.0,
        "char_recall": c["phi_covered"] / c["phi_chars"] if c["phi_chars"] else 0.0,
        "overmask": c["other_masked"] / c["other_chars"] if c["other_chars"] else 0.0,
    }


def evaluate(docs: list[Document], preds: Predictions) -> dict:
    """Corpus-level metrics. See the module docstring for definitions."""
    total = Counter()
    for c in _doc_counts(docs, preds):
        total.update(c)
    return _summary(total)


def bootstrap(
    docs: list[Document],
    models: Mapping[str, Predictions],
    metrics: Iterable[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Metrics on ``n_boot`` resamples of the documents, with columns ``(model, metric)``.

    Whole documents are drawn with replacement, because the entities of one report are
    not independent. Every model is scored on the same resamples, so subtracting two
    columns gives a paired comparison. The spread covers the choice of test documents
    only, not the randomness of training.
    """
    metrics = list(metrics)
    weights = np.random.default_rng(seed).multinomial(len(docs), [1 / len(docs)] * len(docs), size=n_boot)
    columns = {}
    for name, preds in models.items():
        counts = pd.DataFrame(_doc_counts(docs, preds)).fillna(0).astype(int)
        totals = weights @ counts.to_numpy()
        # Counter: a count that never occurs reads as 0
        scores = [_summary(Counter(dict(zip(counts.columns, row)))) for row in totals.tolist()]
        for m in metrics:
            columns[(name, m)] = [sc[m] for sc in scores]
    return pd.DataFrame(columns)


MAX_OVERMASK = 0.01  # over-masking budget for every model's high-recall operating point


def pick_threshold(
    metrics_at: Callable[[float], dict],
    max_overmask: float = MAX_OVERMASK,
    lo: float = 0.5,
    hi: float = 1.0,
    iterations: int = 25,
) -> tuple[float | None, dict | None]:
    """High-recall operating point: the lowest leak rate with over-masking <= ``max_overmask``.

    ``metrics_at(th)`` must return ``evaluate()`` for decoding in which a token stays
    ``O`` only if P(O) >= ``th``. Raising ``th`` can only add masked tokens, so coverage
    grows with it: over-masking never falls and leaks never rise. Hence, by bisection:

    1. the largest threshold within the budget is the one with the fewest leaks;
    2. among thresholds with that same number of leaked entities, the smallest is kept:
       the same protection for the least extra masking.

    Returns ``(threshold, metrics)``, or ``(None, None)`` if even ``lo`` is over budget.
    """
    cache: dict[float, dict] = {}

    def at(th: float) -> dict:
        if th not in cache:
            cache[th] = metrics_at(th)
        return cache[th]

    if at(lo)["overmask"] > max_overmask:
        return None, None
    if at(hi)["overmask"] <= max_overmask:
        top = hi
    else:
        top, over = lo, hi
        for _ in range(iterations):
            mid = (top + over) / 2
            if at(mid)["overmask"] <= max_overmask:
                top = mid
            else:
                over = mid

    fewest = at(top)["leaked_entities"]
    if at(lo)["leaked_entities"] <= fewest:
        return lo, at(lo)
    below, best = lo, top
    for _ in range(iterations):
        mid = (below + best) / 2
        if at(mid)["leaked_entities"] <= fewest:
            best = mid
        else:
            below = mid
    return best, at(best)


def per_type(docs: list[Document], preds: Predictions) -> pd.DataFrame:
    """Strict precision/recall/F1 and leak rate per entity type, with support.

    Predicted types absent from the gold standard appear with support 0.
    """
    preds = _clean(docs, preds)
    rows: dict[str, Counter] = defaultdict(Counter)
    for doc in docs:
        gold, pred = set(doc.spans), preds[doc.doc_id]
        for span in gold:
            rows[span[2]]["support"] += 1
            rows[span[2]]["tp"] += span in pred
        for span in pred - gold:
            rows[span[2]]["fp"] += 1
        pred_mask = _mask(len(doc.text), pred)
        for e in doc.entities:
            rows[e.label]["leaked"] += _leaks(doc.text, pred_mask, e)

    df = pd.DataFrame.from_dict(rows, orient="index").reindex(
        columns=["support", "tp", "fp", "leaked"], fill_value=0
    ).fillna(0).astype(int)
    df["fn"] = df.support - df.tp
    with np.errstate(divide="ignore", invalid="ignore"):
        p = df.tp / (df.tp + df.fp)
        r = df.tp / df.support
        df["precision"] = p
        df["recall"] = r
        df["f1"] = np.where((p + r) > 0, 2 * p * r / (p + r), np.where(p.isna() | r.isna(), np.nan, 0.0))
        df["leak_rate"] = df.leaked / df.support
    return df[["support", "precision", "recall", "f1", "leak_rate", "tp", "fp", "fn", "leaked"]].sort_values(
        "support", ascending=False
    )


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------


def _context(text: str, start: int, end: int, width: int) -> str:
    left = text[max(0, start - width):start]
    right = text[end:end + width]
    return f"{left}[[{text[start:end]}]]{right}".replace("\n", "⏎")


def _visible(text: str, pred_mask: bytearray, start: int, end: int) -> str:
    """The entity as a reader of the masked report would see it: ``██ de ██ ████``."""
    return "".join("█" if pred_mask[i] and text[i].isalnum() else text[i] for i in range(start, end))


def error_cases(docs: list[Document], preds: Predictions, width: int = 40) -> pd.DataFrame:
    """One row per error, for manual analysis.

    kind
        ``missed``   gold entity with no overlapping prediction;
        ``type``     a prediction has the same boundaries but another type;
        ``boundary`` overlapping prediction(s) with different boundaries;
        ``spurious`` prediction that overlaps no gold entity.
    ``leaked`` says whether the gold entity leaks under the coverage definition, and
    ``visible`` shows what is left of it after masking.
    """
    preds = _clean(docs, preds)
    rows = []
    for doc in docs:
        gold, pred = set(doc.spans), preds[doc.doc_id]
        pred_mask = _mask(len(doc.text), pred)
        for g in sorted(gold - pred):
            s, e, label = g
            overlapping = sorted(p for p in pred if p[0] < e and p[1] > s)
            same_bounds = [p for p in overlapping if p[:2] == (s, e)]
            kind = "missed" if not overlapping else "type" if same_bounds else "boundary"
            shown = same_bounds or overlapping
            rows.append({
                "doc_id": doc.doc_id,
                "start": s,
                "end": e,
                "kind": kind,
                "gold_label": label,
                "gold_text": doc.text[s:e],
                "pred_label": " | ".join(p[2] for p in shown),
                "pred_text": " | ".join(doc.text[p[0]:p[1]] for p in shown),
                "leaked": _leaks(doc.text, pred_mask, Entity(s, e, label, doc.text[s:e])),
                "visible": _visible(doc.text, pred_mask, s, e),
                "context": _context(doc.text, s, e, width),
            })
        for p in sorted(pred - gold):
            s, e, label = p
            if any(g[0] < e and g[1] > s for g in gold):
                continue  # already reported as a type or boundary error
            rows.append({
                "doc_id": doc.doc_id,
                "start": s,
                "end": e,
                "kind": "spurious",
                "gold_label": "",
                "gold_text": "",
                "pred_label": label,
                "pred_text": doc.text[s:e],
                "leaked": False,
                "visible": "",
                "context": _context(doc.text, s, e, width),
            })
    return pd.DataFrame(
        rows,
        columns=["doc_id", "start", "end", "kind", "gold_label", "gold_text", "pred_label", "pred_text",
                 "leaked", "visible", "context"],
    )


# ---------------------------------------------------------------------------
# Predictions on disk
# ---------------------------------------------------------------------------


def save_predictions(path: str | Path, preds: Predictions, **meta) -> None:
    """Write predictions plus free-form metadata (model, settings, timing) as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "predictions": {doc_id: sorted([list(s) for s in spans]) for doc_id, spans in preds.items()},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def load_predictions(path: str | Path) -> tuple[dict[str, list[Span]], dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    preds = {doc_id: [tuple(s) for s in spans] for doc_id, spans in payload["predictions"].items()}
    return preds, payload["meta"]
