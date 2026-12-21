"""Entity extraction with a local LLM served by Ollama, mapped back to character spans.

The model reads a whole report and returns JSON constrained by a schema: a list of
``{"text", "label"}`` items, one per mention, in order of appearance. It does not return
offsets, so every fragment has to be located in the original text:

1. exact match, at token boundaries (``src.brat.tokenize``), so ``H`` never matches
   inside a word;
2. failing that, a looser match: same tokens, any whitespace between them, any case;
3. failing that, the fragment is *unlocated* (rewritten or invented by the model) and
   counted, never guessed.

Two operating points come out of one model call:

``ordered``
    each returned mention takes one occurrence, walking through the text in order,
    so a name listed twice masks two occurrences;
``all``
    every occurrence of every returned fragment is masked (high recall).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field

from .brat import Document, Span, remove_overlaps, tokenize

# Short definitions written from the MEDDOCAN annotation guidelines.
LABEL_DESCRIPTIONS = {
    "NOMBRE_SUJETO_ASISTENCIA": "the patient's first name or surnames",
    "EDAD_SUJETO_ASISTENCIA": "the patient's age ('43 años', 'tres meses')",
    "SEXO_SUJETO_ASISTENCIA": "the patient's sex as written ('H', 'Mujer', 'varón')",
    "FAMILIARES_SUJETO_ASISTENCIA": "relatives of the patient ('esposa', 'madre de 34 años')",
    "PROFESION": "the patient's occupation",
    "OTROS_SUJETO_ASISTENCIA": "any other detail that could identify the patient",
    "ID_SUJETO_ASISTENCIA": "patient identifiers, such as the medical record number (NHC)",
    "ID_ASEGURAMIENTO": "health insurance numbers (NASS)",
    "ID_CONTACTO_ASISTENCIAL": "identifiers of an episode or visit",
    "NOMBRE_PERSONAL_SANITARIO": "names of doctors, nurses and other health staff",
    "ID_TITULACION_PERSONAL_SANITARIO": "professional licence numbers of health staff (NºCol)",
    "ID_EMPLEO_PERSONAL_SANITARIO": "employee numbers of health staff",
    "FECHAS": "dates of any kind, also partial or in words ('12/09/02', 'enero 2001')",
    "CALLE": "street addresses: street name and number",
    "TERRITORIO": "cities, towns, provinces, regions and postcodes",
    "PAIS": "countries",
    "HOSPITAL": "hospitals and clinics",
    "CENTRO_SALUD": "primary care centres",
    "INSTITUCION": "other organisations: universities, companies, agencies, brands",
    "CORREO_ELECTRONICO": "e-mail addresses",
    "NUMERO_TELEFONO": "telephone numbers",
    "NUMERO_FAX": "fax numbers",
}

INSTRUCTIONS = """You de-identify Spanish clinical case reports. Find every mention of \
personal data that could identify the patient or anyone else in the report, and label it.

Labels:
{labels}

Rules:
- Copy each fragment exactly as it appears in the text: same characters, same spelling.
- List every mention in order of appearance, repeated mentions included.
- A first name and the surnames are separate mentions ('Ernesto', 'Rivera Bueno').
- Do not include field names or punctuation around a value ('Nombre:', 'NHC:').
- Return JSON only, following the schema."""


def entity_schema(labels: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "label": {"type": "string", "enum": labels},
                    },
                    "required": ["text", "label"],
                },
            }
        },
        "required": ["entities"],
    }


def gold_output(doc: Document) -> str:
    """What the model should answer for a document: its gold mentions in order."""
    ents = sorted(doc.entities, key=lambda e: (e.start, e.end))
    return json.dumps({"entities": [{"text": e.text, "label": e.label} for e in ents]}, ensure_ascii=False)


def build_messages(text: str, examples: list[Document], labels: list[str]) -> list[dict]:
    """System prompt, then each few-shot example as a user/assistant turn, then the report."""
    label_lines = "\n".join(f"- {label}: {LABEL_DESCRIPTIONS.get(label, label)}" for label in labels)
    messages = [{"role": "system", "content": INSTRUCTIONS.format(labels=label_lines)}]
    for ex in examples:
        messages += [
            {"role": "user", "content": ex.text},
            {"role": "assistant", "content": gold_output(ex)},
        ]
    messages.append({"role": "user", "content": text})
    return messages


def pick_examples(docs: list[Document], max_chars: int = 2500) -> list[Document]:
    """Two short training documents that together cover the most entity types.

    Ties go to the shorter pair. Deterministic, and decided on train only.
    """
    short = [d for d in docs if len(d.text) <= max_chars]
    types = [{e.label for e in d.entities} for d in short]
    best, best_key = None, None
    for i in range(len(short)):
        for j in range(i + 1, len(short)):
            key = (len(types[i] | types[j]), -(len(short[i].text) + len(short[j].text)))
            if best_key is None or key > best_key:
                best, best_key = (short[i], short[j]), key
    return list(best)


def config_hash(*parts) -> str:
    """Short hash of everything that determines the model's answers (for the cache name)."""
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


def chat(messages: list[dict], schema: dict, model: str, options: dict,
         host: str = "http://127.0.0.1:11434", timeout: int = 600) -> dict:
    """One non-streaming call to Ollama's /api/chat with a JSON-schema ``format``.

    Returns the parsed answer plus Ollama's counters and the wall time.
    """
    import requests

    t0 = time.perf_counter()
    r = requests.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "format": schema,
            "options": options,
            "stream": False,
            "keep_alive": -1,
        },
        timeout=timeout,
    )
    r.raise_for_status()
    out = r.json()
    return {
        "content": out["message"]["content"],
        "done_reason": out.get("done_reason"),
        "prompt_tokens": out.get("prompt_eval_count"),
        "output_tokens": out.get("eval_count"),
        "seconds": time.perf_counter() - t0,
    }


def _complete_items(content: str) -> list:
    """The items an answer cut off by ``num_predict`` finished before the cut."""
    m = re.search(r'"entities"\s*:\s*\[', content)
    if not m:
        return []
    decoder, i, items = json.JSONDecoder(), m.end(), []
    while True:
        while i < len(content) and content[i] in " \t\r\n,":
            i += 1
        try:
            item, i = decoder.raw_decode(content, i)
        except json.JSONDecodeError:
            return items
        items.append(item)


def parse_entities(content: str) -> tuple[list[tuple[str, str]], bool]:
    """``(fragments, ok)``: the ``(text, label)`` items, and whether the JSON was valid.

    Invalid JSON (an answer cut off mid-list) still yields the items completed before the cut.
    """
    ok = True
    try:
        items = json.loads(content)["entities"]
    except (json.JSONDecodeError, KeyError, TypeError):
        items, ok = _complete_items(content), False
    if not isinstance(items, list):
        return [], False
    out = []
    for it in items:
        if isinstance(it, dict) and isinstance(it.get("text"), str) and isinstance(it.get("label"), str):
            if it["text"].strip():
                out.append((it["text"].strip(), it["label"]))
    return out, ok


# ---------------------------------------------------------------------------
# Locating fragments in the text
# ---------------------------------------------------------------------------


@dataclass
class Located:
    ordered: list[Span] = field(default_factory=list)
    all: list[Span] = field(default_factory=list)
    unlocated: list[tuple[str, str]] = field(default_factory=list)
    loose: int = 0  # fragments found only with the looser match


def _bounds(text: str) -> tuple[set[int], set[int]]:
    toks = tokenize(text)
    return {t.start for t in toks}, {t.end for t in toks}


def find_occurrences(text: str, fragment: str, starts: set[int], ends: set[int]) -> tuple[list[tuple[int, int]], bool]:
    """Occurrences of ``fragment`` that start and end on token boundaries.

    Returns ``(occurrences, loose)``; ``loose`` is True when only the looser match
    (same tokens, any whitespace, any case) found something.
    """
    exact = [(m.start(), m.end()) for m in re.finditer(re.escape(fragment), text)]
    exact = [(s, e) for s, e in exact if s in starts and e in ends]
    if exact:
        return exact, False
    parts = [t.text for t in tokenize(fragment)]
    if not parts:
        return [], False
    pattern = r"\s*".join(re.escape(p) for p in parts)
    loose = [(m.start(), m.end()) for m in re.finditer(pattern, text, flags=re.IGNORECASE)]
    loose = [(s, e) for s, e in loose if s in starts and e in ends]
    return loose, bool(loose)


def locate(text: str, fragments: list[tuple[str, str]]) -> Located:
    """Turn the model's ``(text, label)`` mentions into character spans (see module docstring)."""
    starts, ends = _bounds(text)
    out = Located()
    used: set[tuple[int, int]] = set()
    cursor = 0
    for frag, label in fragments:
        occ, loose = find_occurrences(text, frag, starts, ends)
        if not occ:
            out.unlocated.append((frag, label))
            continue
        out.loose += loose
        out.all += [(s, e, label) for s, e in occ]
        free = [o for o in occ if o not in used]
        if not free:
            continue  # more mentions listed than occurrences: already masked
        after = [o for o in free if o[0] >= cursor]
        s, e = after[0] if after else free[0]
        used.add((s, e))
        out.ordered.append((s, e, label))
        cursor = e
    out.ordered, _ = remove_overlaps(out.ordered)  # one label per character, like the other models
    out.all = sorted(set(out.all))  # overlaps kept: this point is about coverage
    return out
