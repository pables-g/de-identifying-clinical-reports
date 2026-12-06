"""Read MEDDOCAN (BRAT standoff) and convert between character spans and BIO tags.

Everything downstream works with character spans ``(start, end, label)`` on the
original ``.txt`` text, ``end`` exclusive, exactly as in BRAT. Tokens and BIO tags
are only an intermediate representation for token-level models (CRF, RoBERTa):
``spans_to_bio`` goes in, ``bio_to_spans`` comes back out.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, NamedTuple

MEDDOCAN_URL = "https://zenodo.org/records/4279323/files/meddocan.zip?download=1"
MEDDOCAN_MD5 = "6a09eb975580fdf56bc7041eadc9c921"

# Folder names that may hold each split inside the zip.
SPLIT_ALIASES = {
    "train": ("train", "training"),
    "dev": ("dev", "development", "valid", "validation"),
    "test": ("test",),
}

Span = tuple[int, int, str]


class Entity(NamedTuple):
    start: int
    end: int
    label: str
    text: str


class Token(NamedTuple):
    text: str
    start: int
    end: int


@dataclass
class Document:
    doc_id: str
    text: str
    entities: list[Entity] = field(default_factory=list)

    @property
    def spans(self) -> list[Span]:
        return [(e.start, e.end, e.label) for e in self.entities]


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_meddocan(data_dir: str | Path) -> Path:
    """Download and unzip MEDDOCAN into ``data_dir``. Safe to call repeatedly.

    Returns the folder the zip was extracted to.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "meddocan.zip"
    out_dir = data_dir / "meddocan"

    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        urllib.request.urlretrieve(MEDDOCAN_URL, tmp)
        tmp.rename(zip_path)

    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    if md5 != MEDDOCAN_MD5:
        raise ValueError(
            f"MD5 mismatch for {zip_path} ({md5}, expected {MEDDOCAN_MD5}). "
            "Delete the file and download it again."
        )

    if not out_dir.exists():
        tmp_dir = data_dir / "meddocan.extracting"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_dir)
        tmp_dir.rename(out_dir)
    return out_dir


# ---------------------------------------------------------------------------
# Reading BRAT
# ---------------------------------------------------------------------------


def read_text(path: str | Path) -> str:
    """Read a file without newline translation.

    BRAT offsets count every character in the file, so a ``\\r\\n`` must stay two
    characters. ``Path.read_text`` would turn it into ``\\n`` and shift offsets.
    """
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def parse_ann(ann_text: str, text: str, doc_id: str = "") -> list[Entity]:
    """Parse the text-bound annotations (``T`` lines) of a ``.ann`` file.

    Discontinuous annotations (``start end;start end``) become one entity per
    fragment. Each single-fragment mention is checked against the text.
    """
    entities: set[Entity] = set()
    for line in ann_text.splitlines():
        if not line.startswith("T"):
            continue  # relations, attributes, notes
        _, info, mention = line.split("\t", 2)
        label, offsets = info.split(" ", 1)
        fragments = [tuple(map(int, frag.split())) for frag in offsets.split(";")]
        for start, end in fragments:
            entities.add(Entity(start, end, label, text[start:end]))
        if len(fragments) == 1 and text[start:end] != mention:
            raise ValueError(
                f"{doc_id}: offsets {start}-{end} give {text[start:end]!r}, "
                f"annotation says {mention!r}"
            )
    return sorted(entities, key=lambda e: (e.start, -e.end, e.label))


def read_document(txt_path: str | Path) -> Document:
    txt_path = Path(txt_path)
    text = read_text(txt_path)
    ann_text = read_text(txt_path.with_suffix(".ann"))
    return Document(txt_path.stem, text, parse_ann(ann_text, text, txt_path.stem))


def find_split_files(root: str | Path, split: str) -> list[Path]:
    """Return the ``.txt`` files of an annotated split, wherever it sits under ``root``.

    A file belongs to the split if one of its parent folders has one of the
    split's names. macOS metadata (``__MACOSX``, ``._*``) is ignored.
    """
    root = Path(root)
    names = SPLIT_ALIASES[split]
    txts = []
    for ann in root.rglob("*.ann"):
        parts = ann.relative_to(root).parts
        if "__MACOSX" in parts or ann.name.startswith("._"):
            continue
        if any(p.lower() in names for p in parts[:-1]):
            txts.append(ann.with_suffix(".txt"))
    if not txts:
        folders = sorted({str(p.parent.relative_to(root)) for p in root.rglob("*.ann")})
        raise FileNotFoundError(
            f"No .ann files for split {split!r} under {root}. Folders with .ann files: {folders}"
        )
    return sorted(txts)


def load_split(root: str | Path, split: str, *, allow_test: bool = False) -> list[Document]:
    """Load every document of a split.

    The test split is locked: only the final evaluation passes ``allow_test=True``.
    """
    if split == "test" and not allow_test:
        raise RuntimeError(
            "The test split is locked until the final evaluation. "
            "Only notebook 05 loads it, with allow_test=True."
        )
    return [read_document(p) for p in find_split_files(root, split)]


# ---------------------------------------------------------------------------
# Tokens and BIO
# ---------------------------------------------------------------------------

# A run of letters, a run of digits, or any other single non-space character.
# Fine-grained on purpose: "Pérez," -> "Pérez" ",", "C/Mayor" -> "C" "/" "Mayor",
# "28012Madrid" -> "28012" "Madrid". Entity boundaries then almost always fall
# on token boundaries.
TOKEN_RE = re.compile(r"[^\W\d_]+|\d+|\S")


def tokenize(text: str) -> list[Token]:
    return [Token(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def remove_overlaps(spans: Iterable[Span]) -> tuple[list[Span], list[Span]]:
    """Keep non-overlapping spans, preferring the earliest and then the longest.

    Returns ``(kept, dropped)``. BIO cannot represent overlapping entities.
    """
    kept, dropped = [], []
    last_end = -1
    for span in sorted(spans, key=lambda s: (s[0], -s[1])):
        if span[0] >= last_end:
            kept.append(span)
            last_end = span[1]
        else:
            dropped.append(span)
    return kept, dropped


def spans_to_bio(tokens: list[Token], spans: Iterable[Span]) -> list[str]:
    """Tag every token that overlaps a span: ``B-`` on the first, ``I-`` on the rest."""
    tags = ["O"] * len(tokens)
    kept, _ = remove_overlaps(spans)
    for start, end, label in kept:
        inside = [i for i, t in enumerate(tokens) if t.start < end and t.end > start]
        for k, i in enumerate(inside):
            tags[i] = f"{'B' if k == 0 else 'I'}-{label}"
    return tags


def bio_to_spans(tokens: list[Token], tags: list[str]) -> list[Span]:
    """Decode BIO tags into character spans.

    Lenient decoding: an ``I-X`` that follows ``O`` or a different type starts a
    new entity instead of being discarded, because a dropped entity is a leak.
    """
    spans: list[Span] = []
    current: list | None = None  # [start, end, label]
    for tok, tag in zip(tokens, tags, strict=True):
        if tag == "O":
            if current:
                spans.append(tuple(current))
            current = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B" or current is None or current[2] != label:
            if current:
                spans.append(tuple(current))
            current = [tok.start, tok.end, label]
        else:
            current[1] = tok.end
    if current:
        spans.append(tuple(current))
    return spans


def doc_to_bio(doc: Document) -> tuple[list[Token], list[str]]:
    tokens = tokenize(doc.text)
    return tokens, spans_to_bio(tokens, doc.spans)


def misaligned_entities(doc: Document, tokens: list[Token] | None = None) -> list[Entity]:
    """Entities whose start or end does not fall on a token boundary.

    A token-level model cannot reproduce these spans exactly.
    """
    tokens = tokens if tokens is not None else tokenize(doc.text)
    starts = {t.start for t in tokens}
    ends = {t.end for t in tokens}
    return [e for e in doc.entities if e.start not in starts or e.end not in ends]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def entity_labels(docs: Iterable[Document]) -> list[str]:
    return sorted({e.label for d in docs for e in d.entities})


def bio_label_list(labels: Iterable[str]) -> list[str]:
    """``["O", "B-X", "I-X", ...]`` in a fixed order, for label <-> id maps."""
    out = ["O"]
    for label in sorted(labels):
        out += [f"B-{label}", f"I-{label}"]
    return out
