"""CRF baseline: token features and thin helpers around sklearn-crfsuite.

Documents are tagged as one sequence each (about 540 tokens on average), so the
CRF sees the whole report and its header structure.
"""

from __future__ import annotations

import string

from .brat import Document, Span, Token, bio_to_spans, spans_to_bio, tokenize

PUNCT = set(string.punctuation) | {"º", "ª", "¿", "¡", "«", "»", "–", "—", "·"}


def word_shape(w: str) -> str:
    """Compressed shape: 'Madrid' -> 'Xx', '28016' -> 'd', 'C/' -> 'Xo'."""
    out = []
    for ch in w:
        c = "X" if ch.isupper() else "x" if ch.islower() else "d" if ch.isdigit() else "o"
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


def _basic(w: str) -> dict:
    """Features of a token on its own; reused for the context window."""
    return {
        "lower": w.lower(),
        "shape": word_shape(w),
        "istitle": w.istitle(),
        "isupper": w.isupper(),
        "isdigit": w.isdigit(),
    }


def doc_features(text: str, tokens: list[Token]) -> list[dict]:
    """Features for every token of a document.

    Besides the usual lexical features and a ±2 window, two features target the
    templated header found in notebook 01 (``Nombre: …``, ``Sexo: H``, ``NºCol: …``):

    key
        the last word before the most recent ``:`` on the same line
        (``sexo`` for the ``H`` in ``Edad: 70 años Sexo: H``), or ``-``;
    line_pos
        position of the token in its line (0, 1, 2, 3+).
    """
    basic = [_basic(t.text) for t in tokens]
    feats = []
    key, last_word, pos_in_line, prev_end = "-", None, 0, 0
    for i, tok in enumerate(tokens):
        gap = text[prev_end:tok.start]
        if i == 0 or "\n" in gap:
            key, last_word, pos_in_line = "-", None, 0
        w = tok.text
        f = {
            "bias": 1.0,
            **basic[i],
            "prefix2": w[:2].lower(),
            "prefix3": w[:3].lower(),
            "suffix2": w[-2:].lower(),
            "suffix3": w[-3:].lower(),
            "isalpha": w.isalpha(),
            "ispunct": all(ch in PUNCT for ch in w),
            "n_digits": str(len(w)) if w.isdigit() else "-",
            "space_before": i > 0 and gap != "",
            "line_pos": str(min(pos_in_line, 3)),
            "key": key,
        }
        for offset in (-2, -1, 1, 2):
            j = i + offset
            if 0 <= j < len(tokens):
                f.update({f"{offset:+d}:{k}": v for k, v in basic[j].items()})
            else:
                f[f"{offset:+d}:pad"] = True
        feats.append(f)

        # State for the next token.
        if w == ":" and last_word:
            key = last_word
        elif w.isalpha():
            last_word = w.lower()
        pos_in_line += 1
        prev_end = tok.end
    return feats


def featurize(docs: list[Document]) -> tuple[list[list[Token]], list[list[dict]]]:
    tokens = [tokenize(d.text) for d in docs]
    return tokens, [doc_features(d.text, t) for d, t in zip(docs, tokens)]


def bio_targets(docs: list[Document], tokens: list[list[Token]]) -> list[list[str]]:
    return [spans_to_bio(t, d.spans) for d, t in zip(docs, tokens)]


def train_crf(X, y, c1: float = 0.1, c2: float = 0.1, max_iterations: int = 100):
    import sklearn_crfsuite

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=max_iterations,
        all_possible_transitions=True,
    )
    crf.fit(X, y)
    return crf


def tags_from_marginals(marginals: list[dict[str, float]], min_o_prob: float) -> list[str]:
    """Per-token decoding with a recall knob.

    A token is ``O`` only if P(O) >= ``min_o_prob``; otherwise it gets the most
    probable entity tag. Raising ``min_o_prob`` above 0.5 masks more tokens:
    more recall, fewer leaks, more over-masking.
    """
    tags = []
    for m in marginals:
        if m.get("O", 0.0) >= min_o_prob:
            tags.append("O")
        else:
            tags.append(max((t for t in m if t != "O"), key=m.__getitem__))
    return tags


def spans_from_tags(docs: list[Document], tokens: list[list[Token]], tags: list[list[str]]) -> dict[str, list[Span]]:
    return {d.doc_id: bio_to_spans(t, tg) for d, t, tg in zip(docs, tokens, tags)}


def predict_spans(
    crf,
    docs: list[Document],
    features: tuple[list[list[Token]], list[list[dict]]] | None = None,
    min_o_prob: float | None = None,
) -> dict[str, list[Span]]:
    """Predict character spans. ``min_o_prob=None`` uses Viterbi decoding.

    Pass ``features`` (the output of ``featurize``) to avoid recomputing them.
    """
    tokens, X = features if features is not None else featurize(docs)
    if min_o_prob is None:
        tags = crf.predict(X)
    else:
        tags = [tags_from_marginals(m, min_o_prob) for m in crf.predict_marginals(X)]
    return spans_from_tags(docs, tokens, tags)
