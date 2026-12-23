"""Reference model: ``BSC-NLP4BIA/bsc-bio-ehr-es-meddocan``, used as published.

A RoBERTa fine-tuned on MEDDOCAN by the Barcelona Supercomputing Center. It is not
trained here, only run, to place this project's models against a published one.

Its authors ask for the input to be split into words the way it was in training, so
this module follows their inference script rather than this project's tokenizer
(https://github.com/nlp4bia-bsc/hugging-face-pipeline, ``scripts/simple_inference.py``):

* one sentence at a time: lines, then spaCy's rule-based Spanish sentencizer;
* words are runs of letters and digits, or any other single character;
* each word takes the tag of its first subword.

The spans come back on the original text, following the common contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .brat import Document, Span, Token
from .roberta import Encoded, encode_docs, predict_window_probs, spans_from_probs, word_probs

CHECKPOINT = "BSC-NLP4BIA/bsc-bio-ehr-es-meddocan"
REVISION = "c19c9fab432235ad9388a4dd16c59a299777a2a5"

# Same character classes as the authors' script, without the whitespace.
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+|[^0-9A-Za-zÀ-ÖØ-öø-ÿ\s]")
LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")


def split_words(text: str) -> list[Token]:
    return [Token(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def split_sentences(docs: list[Document]) -> tuple[list[Document], list[tuple[str, int]]]:
    """One small document per sentence, and where each comes from: ``(doc_id, offset)``."""
    import spacy

    nlp = spacy.blank("es")
    nlp.add_pipe("sentencizer")
    pieces, origin = [], []
    for doc in docs:
        for line in LINE_RE.finditer(doc.text):
            for sent in nlp(line.group()).sents:
                start = line.start() + sent.start_char
                if not sent.text.strip():
                    continue
                if doc.text[start:start + len(sent.text)] != sent.text:
                    raise ValueError(f"{doc.doc_id}: sentence offsets do not match the text at {start}")
                pieces.append(Document(f"{doc.doc_id}#{len(pieces)}", sent.text))
                origin.append((doc.doc_id, start))
    return pieces, origin


@dataclass
class ReferenceOutput:
    """Word probabilities for every sentence, decodable at any threshold."""

    doc_ids: list[str]
    pieces: list[Document]
    origin: list[tuple[str, int]]
    enc: Encoded
    probs: list[np.ndarray]
    labels: list[str]

    def spans(self, min_o_prob: float | None = None) -> dict[str, list[Span]]:
        """Spans on the original documents. Same decoding rules as ``src.roberta``."""
        by_piece = spans_from_probs(self.pieces, self.enc, self.probs, self.labels, min_o_prob)
        out: dict[str, list[Span]] = {doc_id: [] for doc_id in self.doc_ids}
        for piece, (doc_id, offset) in zip(self.pieces, self.origin):
            out[doc_id] += [(s + offset, e + offset, label) for s, e, label in by_piece[piece.doc_id]]
        return out


def run_reference(model, tokenizer, docs: list[Document]) -> ReferenceOutput:
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    pieces, origin = split_sentences(docs)
    enc = encode_docs(pieces, tokenizer, split_words=split_words)
    probs = word_probs(enc, predict_window_probs(model, enc, tokenizer), o_index=labels.index("O"))
    return ReferenceOutput([d.doc_id for d in docs], pieces, origin, enc, probs, labels)
