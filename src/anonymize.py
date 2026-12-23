"""Turn a report and its predicted spans into a de-identified text.

Two modes:

``tags``
    each entity becomes a Spanish tag, such as ``[NOMBRE]``. The safest choice.
``pseudonyms``
    each entity becomes a made-up value of the same kind. The same value always gets the
    same substitute within a report, names word by word (so ``Rivera`` matches
    ``Ernesto Rivera Bueno``), and every date moves by the same number of days.

An entity without a safe substitute falls back to its tag: a sex, a relative or an
occupation (a made-up one would falsify the report), or a value in an unexpected format.
The original is never kept.
"""

from __future__ import annotations

import random
import re
import secrets
import unicodedata
from datetime import date, timedelta
from typing import Callable, Iterable

from .brat import Span, remove_overlaps

TAGS = {
    "NOMBRE_SUJETO_ASISTENCIA": "NOMBRE",
    "EDAD_SUJETO_ASISTENCIA": "EDAD",
    "SEXO_SUJETO_ASISTENCIA": "SEXO",
    "FAMILIARES_SUJETO_ASISTENCIA": "FAMILIAR",
    "PROFESION": "PROFESIÓN",
    "OTROS_SUJETO_ASISTENCIA": "OTRO DATO",
    "ID_SUJETO_ASISTENCIA": "ID PACIENTE",
    "ID_ASEGURAMIENTO": "ID SEGURO",
    "ID_CONTACTO_ASISTENCIAL": "ID CONTACTO",
    "NOMBRE_PERSONAL_SANITARIO": "NOMBRE SANITARIO",
    "ID_TITULACION_PERSONAL_SANITARIO": "ID COLEGIADO",
    "ID_EMPLEO_PERSONAL_SANITARIO": "ID EMPLEADO",
    "FECHAS": "FECHA",
    "CALLE": "DIRECCIÓN",
    "TERRITORIO": "LUGAR",
    "PAIS": "PAÍS",
    "HOSPITAL": "HOSPITAL",
    "CENTRO_SALUD": "CENTRO DE SALUD",
    "INSTITUCION": "INSTITUCIÓN",
    "CORREO_ELECTRONICO": "CORREO",
    "NUMERO_TELEFONO": "TELÉFONO",
    "NUMERO_FAX": "FAX",
}

Segment = tuple[str, str | None]  # a piece of the report and its label (None: not masked)


def merge_spans(text: str, spans: Iterable[Span]) -> list[Span]:
    """Join neighbours of the same type with nothing but spaces between them.

    The high-recall threshold can split one entity into several pieces.
    """
    out: list[Span] = []
    for start, end, label in remove_overlaps(spans)[0]:
        if out and out[-1][2] == label and not text[out[-1][1]:start].strip(" \t"):
            out[-1] = (out[-1][0], end, label)
        else:
            out.append((start, end, label))
    return out


def segments(text: str, spans: Iterable[Span]) -> list[Segment]:
    """Cut the report into masked and unmasked pieces; joined back, they give ``text``."""
    out: list[Segment] = []
    at = 0
    for start, end, label in merge_spans(text, spans):
        if start > at:
            out.append((text[at:start], None))
        out.append((text[start:end], label))
        at = end
    if at < len(text):
        out.append((text[at:], None))
    return out


def deidentify(text: str, spans: Iterable[Span], mode: str = "tags", seed: int | None = None) -> str:
    """The report with every span replaced. ``seed`` only fixes the made-up values (for tests)."""
    if mode not in ("tags", "pseudonyms"):
        raise ValueError(f"unknown mode {mode!r}")
    pseudo = Pseudonymizer(text, seed) if mode == "pseudonyms" else None
    out = []
    for piece, label in segments(text, spans):
        if label is None:
            out.append(piece)
        else:
            substitute = pseudo(piece, label) if pseudo else None
            out.append(substitute or f"[{TAGS.get(label, label)}]")
    return "".join(out)


# ---------------------------------------------------------------------------
# Made-up values
# ---------------------------------------------------------------------------

WORD = re.compile(r"[^\W\d_]+")
SMALL_WORDS = {"a", "de", "del", "e", "el", "la", "las", "los", "y"}
TITLES = {"don", "doña", "dr", "dra", "sr", "sra"}
COUNTRIES = (
    "Argentina", "Bélgica", "Bolivia", "Chile", "Colombia", "Ecuador", "Francia",
    "Irlanda", "Italia", "México", "Perú", "Portugal", "Uruguay",
)

MONTHS = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)
MONTH_NUMBER = {m: i for i, m in enumerate(MONTHS, 1)}
MONTH_NUMBER |= {m[:3]: i for i, m in enumerate(MONTHS, 1)}
MONTH_NUMBER |= {"setiembre": 9, "sept": 9, "set": 9}
_MONTH = "|".join(sorted(MONTH_NUMBER, key=len, reverse=True))
_LEAD = r"(?P<lead>(?:(?:a|el|en|de|del|día|mes|año|principios|mediados|finales)\s+)*)"

FULL_DATE = re.compile(r"(\d{1,4})(\s?[/.-]\s?)(\d{1,2})\2(\d{1,4})")
MONTH_YEAR = re.compile(r"(\d{1,2})([/-])(\d{4})")
WORD_DATE = re.compile(
    _LEAD + r"(?:(?P<day>\d{1,2})(?P<gap1>\s+(?:de\s+)?|[-/.]))?"
    rf"(?P<month>{_MONTH})"
    r"(?:(?P<gap2>\s+(?:del?\s+)?(?:año\s+)?|\s?[-/.,]\s?)(?P<year>\d{4}|\d{2}))?",
    re.IGNORECASE,
)
YEAR = re.compile(_LEAD + r"(?P<year>(?:19|20)\d{2})", re.IGNORECASE)
AGE = re.compile(r"(\d{1,3})(\s*(?:años?(?:\s+de\s+edad)?|a\.?)?)", re.IGNORECASE)
MIN_AGE = 25  # below this, moving an age by years changes its clinical meaning


def _key(s: str) -> str:
    """Lower case, no accents, single spaces: how two mentions are compared."""
    s = unicodedata.normalize("NFKD", s.lower())
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).split())


def _like(value: str, original: str) -> str:
    """Copy the letter case of the original."""
    if len(original) > 1 and original.isupper():
        return value.upper()
    return value.lower() if original.islower() else value


class Pseudonymizer:
    """Made-up values for one report. Calling it returns ``None`` when there is no safe one."""

    def __init__(self, text: str, seed: int | None = None):
        # Only Faker's Spanish word lists are used; what is drawn from them is checked in _pick.
        from faker.providers.address.es_ES import Provider as Address
        from faker.providers.person.es_ES import Provider as Person

        # Unpredictable by default: with a known seed the date shift could be undone.
        seed = secrets.randbits(64) if seed is None else seed
        self.rng = random.Random(seed)
        self.text = text
        # No substitute may reuse a word of the report, nor one already given to something else.
        self.taken = {_key(w) for w in WORD.findall(text)}
        self.cache: dict[tuple[str, str], str | None] = {}

        def single_words(names) -> list[str]:
            return sorted({n for n in names if WORD.fullmatch(n)})

        self.male = single_words(Person.first_names_male)
        self.female = single_words(Person.first_names_female)
        self.surnames = single_words(Person.last_names)
        self.male_keys = {_key(n) for n in self.male}
        self.female_keys = {_key(n) for n in self.female}
        self.surname_keys = {_key(n) for n in self.surnames}
        self.places = sorted(set(Address.states) - {"Ciudad"})  # "Ciudad" is a cut-off entry in Faker

        # 1 to 3 years back plus 2 to 10 months: every year and every month changes.
        self.date_shift = timedelta(days=-(365 * self.rng.randint(1, 3) + self.rng.randint(62, 300)))
        self.age_shift = self.rng.choice((-3, -2, 2, 3))

        numbers = self._scramble
        self.makers: dict[str, tuple[str, Callable[[str], str | None]]] = {
            "NOMBRE_SUJETO_ASISTENCIA": ("name", self._name),
            "NOMBRE_PERSONAL_SANITARIO": ("name", self._name),
            "EDAD_SUJETO_ASISTENCIA": ("age", self._age),
            "FECHAS": ("date", self._date),
            "CALLE": ("street", self._street),
            "TERRITORIO": ("place", self._place),
            "PAIS": ("country", lambda s: self._pick(COUNTRIES)),
            "HOSPITAL": ("hospital", self._hospital),
            "CENTRO_SALUD": ("centre", lambda s: self._prefixed("Centro de Salud")),
            "INSTITUCION": ("institution", lambda s: self._prefixed("Instituto")),
            "CORREO_ELECTRONICO": ("email", self._email),
            "NUMERO_TELEFONO": ("phone", numbers),
            "NUMERO_FAX": ("phone", numbers),
            "ID_SUJETO_ASISTENCIA": ("id", numbers),
            "ID_ASEGURAMIENTO": ("id", numbers),
            "ID_CONTACTO_ASISTENCIAL": ("id", numbers),
            "ID_TITULACION_PERSONAL_SANITARIO": ("id", numbers),
            "ID_EMPLEO_PERSONAL_SANITARIO": ("id", numbers),
        }

    def __call__(self, original: str, label: str) -> str | None:
        if label not in self.makers:
            return None
        kind, make = self.makers[label]
        key = (kind, _key(original))
        if key not in self.cache:
            value = make(original)
            self.cache[key] = value if value and _key(value) != key[1] else None
        return self.cache[key]

    def _pick(self, options) -> str | None:
        """An option none of whose words is taken; its words become taken."""
        for _ in range(200):
            value = self.rng.choice(options)
            words = {_key(w) for w in WORD.findall(value)} - SMALL_WORDS
            if not words & self.taken:
                self.taken |= words
                return value
        return None

    # Names --------------------------------------------------------------

    def _name(self, original: str) -> str | None:
        words = WORD.findall(original)
        content = [w for w in words if _key(w) not in SMALL_WORDS | TITLES]
        if not content or re.search(r"\d", original):
            return None
        subs = {w: self._name_word(w, first=w == content[0]) for w in content}
        if None in subs.values():
            return None
        return WORD.sub(lambda m: subs.get(m.group(), m.group()), original)

    def _name_word(self, word: str, first: bool) -> str | None:
        key = ("word", _key(word))
        if key not in self.cache:
            if len(word) == 1:  # an initial
                letters = [c for c in "ABCDEFGHIJLMNPRSTV" if _key(c) != key[1]]
                self.cache[key] = self.rng.choice(letters)
            else:
                pool = self.surnames
                if first or key[1] not in self.surname_keys:  # "Martín" is a name or a surname
                    if key[1] in self.female_keys:
                        pool = self.female
                    elif key[1] in self.male_keys:
                        pool = self.male
                self.cache[key] = self._pick(pool)
        value = self.cache[key]
        return value and _like(value, word)

    def _email(self, original: str) -> str | None:
        if "@" not in original:
            return None  # a fragment of an address
        name, surname = self._pick(self.male + self.female), self._pick(self.surnames)
        if not name or not surname:
            return None
        user = _key(f"{name}.{surname}")
        return f"{user}@example.org"

    # Places -------------------------------------------------------------

    def _street(self, original: str) -> str | None:
        name, surname = self._pick(self.male + self.female), self._pick(self.surnames)
        if not name or not surname:
            return None
        street = f"{self.rng.choice(('Calle', 'Avenida', 'Paseo', 'Plaza'))} {name} {surname}"
        return f"{street}, {self.rng.randint(1, 150)}" if re.search(r"\d", original) else street

    def _place(self, original: str) -> str | None:
        if re.fullmatch(r"\d{5}", original):
            return self._scramble(original, lambda: f"{self.rng.randint(1, 52):02d}{self.rng.randint(0, 999):03d}")
        if re.search(r"\d", original):
            return None
        value = self._pick(self.places)
        return value and _like(value, original)

    def _hospital(self, original: str) -> str | None:
        name, surname = self._pick(self.male + self.female), self._pick(self.surnames)
        return f"Hospital {name} {surname}" if name and surname else None

    def _prefixed(self, prefix: str) -> str | None:
        surname = self._pick(self.surnames)
        return surname and f"{prefix} {surname}"

    # Numbers ------------------------------------------------------------

    def _scramble(self, original: str, make: Callable[[], str] | None = None) -> str | None:
        """Random digits and letters in the format of the original, not found in the report."""
        if not re.search(r"\d", original):
            return None  # a word such as "lactante" or "casado", not a number

        def shuffled() -> str:
            out = []
            for c in original:
                if c.isdigit():
                    out.append(str(self.rng.randint(0, 9)))
                elif c.isalpha():
                    letter = self.rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
                    out.append(letter if c.isupper() else letter.lower())
                else:
                    out.append(c)
            return "".join(out)

        for _ in range(100):
            value = (make or shuffled)()
            if value not in self.text:
                return value
        return None

    def _age(self, original: str) -> str | None:
        m = AGE.fullmatch(original.strip())
        if not m or int(m[1]) < MIN_AGE:
            return None
        return f"{int(m[1]) + self.age_shift}{m[2]}"

    # Dates --------------------------------------------------------------

    def _shift(self, year: str | None, month: int, day: int) -> tuple[date, str | None]:
        """Move a date; the year comes back as text with as many digits as it had."""
        if year is None:
            y = 2000  # any leap year
        elif len(year) == 2:
            y = int(year) + (2000 if int(year) <= 30 else 1900)
        else:
            y = int(year)
        new = date(y, month, day) + self.date_shift
        return new, None if year is None else str(new.year)[-len(year):]

    def _date(self, original: str) -> str | None:
        try:
            return self._parse_date(original.strip())
        except (ValueError, OverflowError):  # not a real date, such as 31/02/2001
            return None

    def _parse_date(self, s: str) -> str | None:
        if m := FULL_DATE.fullmatch(s):
            a, sep, month, b = m.groups()
            year_first = len(a) == 4
            year, day = (a, b) if year_first else (b, a)
            if len(year) not in (2, 4) or len(day) > 2:
                return None
            new, new_year = self._shift(year, int(month), int(day))
            new_day = f"{new.day:0{len(day)}d}"
            parts = [new_day, f"{new.month:0{len(month)}d}", new_year]
            return sep.join(reversed(parts) if year_first else parts)

        if m := MONTH_YEAR.fullmatch(s):
            new, new_year = self._shift(m[3], int(m[1]), 15)
            return f"{new.month:0{len(m[1])}d}{m[2]}{new_year}"

        if m := WORD_DATE.fullmatch(s):
            day, month, year = m["day"], m["month"], m["year"]
            new, new_year = self._shift(year, MONTH_NUMBER[month.lower()], int(day or 15))
            name = MONTHS[new.month - 1]
            if month.lower() not in MONTHS and month.lower() != "setiembre":
                name = name[:3]
            name = name.capitalize() if month[0].isupper() else name
            out = m["lead"] + (f"{new.day}{m['gap1']}" if day else "") + _like(name, month)
            return out + (f"{m['gap2']}{new_year}" if year else "")

        if m := YEAR.fullmatch(s):
            return m["lead"] + self._shift(m["year"], 7, 1)[1]
        return None
