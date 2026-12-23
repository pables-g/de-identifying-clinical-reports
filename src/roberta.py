"""Token classification with a RoBERTa encoder on documents longer than 512 subwords.

The model gets the same words as the CRF (``src.brat.tokenize``), passed with
``is_split_into_words=True``. Each document is tokenized once into subwords and then
cut into windows that overlap by ``stride`` subwords and fit the 512-position limit.
Only the first subword of each word carries a label; the other subwords and the
special tokens get ``-100``.

At inference, each word takes the class probabilities of its first subword. That
subword can appear in more than one window, so the window where it has the most
context on both sides is used (the "max context" rule from BERT's SQuAD code). The
word tags are then turned back into character spans with ``bio_to_spans``, so the
output follows the common contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .brat import Document, Span, Token, bio_to_spans, spans_to_bio, tokenize

MAX_LENGTH = 512
STRIDE = 128
IGNORE = -100
CONTENT_OFFSET = 1  # RoBERTa windows are <s> + subwords + </s>


@dataclass
class Encoded:
    """Model inputs for a list of documents, plus what is needed to map back to words."""

    tokens: list[list[Token]]  # words of each document
    first_subword: list[np.ndarray]  # per document: index of each word's first subword (-1 if none)
    n_subwords: list[int]  # subwords per document
    windows: list[dict]  # model inputs: input_ids, attention_mask and, when labelled, labels
    window_doc: list[int]  # document index of each window
    window_start: list[int]  # index, within its document, of the window's first subword
    window_len: list[int]  # subwords in the window, special tokens excluded


def window_starts(n: int, size: int, stride: int) -> list[int]:
    """Start offsets of windows of ``size`` subwords that overlap by ``stride`` and cover ``n``."""
    step = size - stride
    if step <= 0:
        raise ValueError("stride must be smaller than the window size")
    starts = [0]
    while starts[-1] + size < n:
        starts.append(starts[-1] + step)
    return starts


def check_word_start(tokenizer) -> None:
    """Every word must start with exactly one word-initial marker (``Ġ``), as in pretraining.

    Words are passed with a leading space, so this holds whether or not the tokenizer
    honours ``add_prefix_space`` (transformers 5 no longer patches it into the backend
    after loading); byte-level BPE only adds a prefix space when there is none.
    """
    words = [" de", " el"]  # each is one token, Ġde / Ġel, in any Spanish byte-level vocabulary
    batch = tokenizer(words, is_split_into_words=True, add_special_tokens=False)
    pieces = tokenizer.convert_ids_to_tokens(batch["input_ids"])
    if pieces != ["Ġde", "Ġel"]:
        raise ValueError(f"expected ['Ġde', 'Ġel'] from pre-split words, got {pieces}")


def encode_docs(
    docs: list[Document],
    tokenizer,
    label2id: dict[str, int] | None = None,
    max_length: int = MAX_LENGTH,
    stride: int = STRIDE,
    split_words: Callable[[str], list[Token]] = tokenize,
) -> Encoded:
    """Tokenize documents into overlapping windows; with ``label2id``, add word labels.

    The tokenizer must be a fast RoBERTa tokenizer loaded with ``add_prefix_space=True``.
    Whole documents are tokenized without truncation and cut into windows here, so the
    one-off warning about sequences longer than the model maximum can be ignored.
    ``split_words`` changes the word segmentation, for a model trained on another one.
    """
    if not tokenizer.is_fast:
        raise ValueError("a fast tokenizer is needed (word_ids)")
    tokens = [split_words(d.text) for d in docs]
    check_word_start(tokenizer)
    batch = tokenizer(
        [[" " + t.text for t in toks] for toks in tokens],
        is_split_into_words=True,
        add_special_tokens=False,
    )
    # Windows are built by hand as <s> + subwords + </s> (transformers 5 dropped
    # build_inputs_with_special_tokens).
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("the tokenizer needs cls and sep tokens (<s>, </s>)")
    size = max_length - 2
    enc = Encoded(tokens, [], [], [], [], [], [])

    for d, (doc, toks) in enumerate(zip(docs, tokens)):
        ids = batch["input_ids"][d]
        word_ids = batch.word_ids(d)
        first = np.full(len(toks), -1)
        for g, w in enumerate(word_ids):
            if w is not None and first[w] == -1:
                first[w] = g
        enc.first_subword.append(first)
        enc.n_subwords.append(len(ids))

        sub_labels = None
        if label2id is not None:
            word_tags = spans_to_bio(toks, doc.spans)
            sub_labels = [
                label2id[word_tags[w]] if w is not None and first[w] == g else IGNORE
                for g, w in enumerate(word_ids)
            ]

        for s in window_starts(len(ids), size, stride):
            chunk = ids[s:s + size]
            input_ids = [cls_id, *chunk, sep_id]
            window = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
            if sub_labels is not None:
                tail = len(input_ids) - CONTENT_OFFSET - len(chunk)
                window["labels"] = [IGNORE] * CONTENT_OFFSET + sub_labels[s:s + size] + [IGNORE] * tail
            enc.windows.append(window)
            enc.window_doc.append(d)
            enc.window_start.append(s)
            enc.window_len.append(len(chunk))
    return enc


def missing_words(enc: Encoded) -> int:
    """Words that produced no subword (they cannot be predicted and default to ``O``)."""
    return int(sum((f < 0).sum() for f in enc.first_subword))


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def window_probs_from_logits(logits: np.ndarray, enc: Encoded) -> list[np.ndarray]:
    """Per-window class probabilities on content positions, from padded logits
    ``[n_windows, length, n_labels]`` in the order of ``enc.windows`` (as ``Trainer`` returns them)."""
    return [
        _softmax(logits[i, CONTENT_OFFSET:CONTENT_OFFSET + n].astype(np.float32))
        for i, n in enumerate(enc.window_len)
    ]


def gold_window_probs(enc: Encoded, n_labels: int) -> list[np.ndarray]:
    """One-hot "probabilities" from the window labels: runs the decoding path without a model."""
    out = []
    for w, n in zip(enc.windows, enc.window_len):
        labels = np.array(w["labels"][CONTENT_OFFSET:CONTENT_OFFSET + n])
        probs = np.zeros((n, n_labels), dtype=np.float32)
        keep = labels != IGNORE
        probs[np.flatnonzero(keep), labels[keep]] = 1.0
        out.append(probs)
    return out


def predict_window_probs(model, enc: Encoded, tokenizer, batch_size: int = 32) -> list[np.ndarray]:
    """Run the model over every window (fp16 autocast on GPU); content-position probabilities."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    out: list[np.ndarray | None] = [None] * len(enc.windows)
    order = np.argsort([len(w["input_ids"]) for w in enc.windows])  # similar lengths, less padding
    with torch.inference_mode():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            width = max(len(enc.windows[i]["input_ids"]) for i in idx)
            ids = torch.full((len(idx), width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                x = enc.windows[i]["input_ids"]
                ids[r, :len(x)] = torch.tensor(x)
                mask[r, :len(x)] = 1
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for r, i in enumerate(idx):
                out[i] = probs[r, CONTENT_OFFSET:CONTENT_OFFSET + enc.window_len[i]]
    return out


def word_probs(enc: Encoded, window_probs: list[np.ndarray], o_index: int = 0) -> list[np.ndarray]:
    """Class probabilities per word, ``[n_words, n_labels]`` per document.

    Each word takes the probabilities of its first subword from the window where that
    subword is furthest from both window edges.
    """
    n_labels = window_probs[0].shape[-1]
    out = [np.zeros((len(t), n_labels), dtype=np.float32) for t in enc.tokens]
    best = [np.full(len(t), -1) for t in enc.tokens]
    for i, probs in enumerate(window_probs):
        d, s, n = enc.window_doc[i], enc.window_start[i], enc.window_len[i]
        first = enc.first_subword[d]
        words = np.flatnonzero((first >= s) & (first < s + n))
        pos = first[words] - s
        score = np.minimum(pos, n - 1 - pos)
        better = score > best[d][words]
        words, pos, score = words[better], pos[better], score[better]
        out[d][words] = probs[pos]
        best[d][words] = score
    for d in range(len(out)):
        out[d][best[d] < 0, o_index] = 1.0  # words without a subword stay O
    return out


def tags_from_probs(probs: np.ndarray, labels: list[str], min_o_prob: float | None = None) -> list[str]:
    """Word tags. ``None``: argmax. Otherwise a word is ``O`` only if P(O) >= ``min_o_prob``,
    else it gets its most probable entity tag (same rule as the CRF marginals)."""
    o = labels.index("O")
    if min_o_prob is None:
        ids = probs.argmax(axis=1)
    else:
        entity = probs.copy()
        entity[:, o] = -1.0
        ids = np.where(probs[:, o] >= min_o_prob, o, entity.argmax(axis=1))
    return [labels[i] for i in ids]


def spans_from_probs(
    docs: list[Document],
    enc: Encoded,
    probs: list[np.ndarray],
    labels: list[str],
    min_o_prob: float | None = None,
) -> dict[str, list[Span]]:
    return {
        doc.doc_id: bio_to_spans(toks, tags_from_probs(p, labels, min_o_prob))
        for doc, toks, p in zip(docs, enc.tokens, probs)
    }
