"""CSV files as dataset tables. The same rules are implemented in web/src/lib/datasets/csv.ts;
tests/fixtures/csv_cases.json holds the cases both implementations must agree on (results, or
an error code with its column / row).

- RFC 4180: double-quoted fields (may hold separators, newlines and "" for a quote), LF, CRLF or
  CR line ends, an optional UTF-8 BOM. Blank lines are skipped. A quote inside an unquoted field
  is an ordinary character.
- The separator is the one of , ; tab that occurs most often in the header line outside quotes
  (comma on a tie or none).
- A header row is required; names are trimmed, must be non-empty and distinct.
- Cells are trimmed. Missing: empty, NA, N/A, NaN, null, ?, - (any case). Numbers: dot decimals,
  optional sign and exponent (NUMBER). Anything else is text.
- Features: every column except the target and the excluded ones; text in one is an error.
- Target (default: the last column): rows where it is missing are dropped.
  Classification: if every value is a number, classes are ordered by value (named by their first
  spelling); otherwise by their text, in code point order. 2 to 10 classes.
  Regression: every value must be a number (the target), with at least 2 distinct values.
"""
import math
import re
from dataclasses import dataclass

import numpy as np

from tfm_viz.datasets.errors import SpecError

MISSING = {"", "na", "n/a", "nan", "null", "?", "-"}
NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
SEPARATORS = (",", ";", "\t")
MAX_CLASSES = 10


class CsvError(SpecError):
    """A CSV problem: `code` and `params` are what the shared fixtures compare."""

    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.code = code
        self.params = params


@dataclass
class Table:
    features: np.ndarray  # (rows, features) float64, NaN = missing
    labels: np.ndarray  # (rows,) int class index, or float64 target (regression)
    feature_names: list[str]
    class_names: list[str]  # [] for regression
    dropped: int  # rows dropped for a missing target


def detect_separator(text: str) -> str:
    counts = dict.fromkeys(SEPARATORS, 0)
    quoted = False
    for ch in text:
        if ch == '"':
            quoted = not quoted
        elif not quoted and ch in "\r\n":
            break
        elif not quoted and ch in counts:
            counts[ch] += 1
    best = max(SEPARATORS, key=lambda s: counts[s])  # first of the maxima: comma on a tie
    return best if counts[best] > 0 else ","


def parse_csv(text: str) -> list[list[str]]:
    """The records of a CSV text (header first), fields untrimmed."""
    if text.startswith("﻿"):
        text = text[1:]
    sep = detect_separator(text)
    records: list[list[str]] = []
    record: list[str] = []
    field: list[str] = []
    i, n = 0, len(text)
    quoted = False  # inside a quoted field
    at_start = True  # at the start of a field
    quote_record = 0
    while i < n:
        ch = text[i]
        if quoted:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"')
                    i += 1
                else:
                    quoted = False
            else:
                field.append(ch)
        elif ch == '"' and at_start:
            quoted = True
            at_start = False
            quote_record = len(records) + 1
        elif ch == sep:
            record.append("".join(field))
            field = []
            at_start = True
        elif ch in "\r\n":
            if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                i += 1
            record.append("".join(field))
            if record != [""]:
                records.append(record)
            record, field, at_start = [], [], True
        else:
            field.append(ch)
            at_start = False
        i += 1
    if quoted:
        raise CsvError("unclosed_quote", f"a quoted field opened in record {quote_record} is never closed",
                       row=quote_record - 1)
    record.append("".join(field))
    if record != [""]:
        records.append(record)
    return records


def is_missing(cell: str) -> bool:
    return cell.lower() in MISSING


def number(cell: str) -> float | None:
    return float(cell) if NUMBER.fullmatch(cell) else None


def _codepoints(s: str) -> list[int]:
    return [ord(c) for c in s]


def read_table(text: str, target: str | None = None, exclude: list[str] = (), task: str = "classification") -> Table:
    records = parse_csv(text)
    if not records:
        raise CsvError("empty", "the file is empty")
    header = [h.strip() for h in records[0]]
    for c, name in enumerate(header):
        if not name:
            raise CsvError("empty_column_name", f"column {c + 1} has no name", column=c + 1)
    seen: set[str] = set()
    for name in header:
        if name in seen:
            raise CsvError("duplicate_column", f"the column name '{name}' repeats", column=name)
        seen.add(name)
    for r, record in enumerate(records[1:], start=1):
        if len(record) != len(header):
            raise CsvError("ragged", f"row {r} has {len(record)} fields, the header {len(header)}",
                           row=r, expected=len(header), got=len(record))
    if len(records) < 2:
        raise CsvError("no_rows", "the file has a header but no rows")
    target = header[-1] if target is None else target
    for name in [target, *exclude]:
        if name not in header:
            raise CsvError("unknown_column", f"no column '{name}' (columns: {', '.join(header)})", column=name)
    if target in exclude:
        raise CsvError("target_excluded", f"the target '{target}' is excluded", column=target)
    t = header.index(target)
    feature_cols = [c for c, name in enumerate(header) if c != t and name not in exclude]
    if not feature_cols:
        raise CsvError("no_features", "no feature columns left")

    rows = [[cell.strip() for cell in record] for record in records[1:]]
    for c in feature_cols:
        for r, row in enumerate(rows, start=1):
            cell = row[c]
            if not is_missing(cell) and number(cell) is None:
                hint = " (use a dot as the decimal separator)" if re.fullmatch(r"[+-]?\d+,\d+", cell) else \
                    " (exclude the column to import the rest)"
                raise CsvError("text_in_feature", f"column '{header[c]}', row {r}: '{cell}' is not a number{hint}",
                               column=header[c], row=r)

    kept = [row for row in rows if not is_missing(row[t])]
    dropped = len(rows) - len(kept)
    values = [row[t] for row in kept]
    numeric = [number(v) for v in values]

    def value(cell: str) -> float:
        return math.nan if is_missing(cell) else float(cell)

    def features() -> np.ndarray:
        x = np.array([[value(row[c]) for c in feature_cols] for row in kept], dtype=np.float64)
        return x.reshape(len(kept), len(feature_cols))

    if task == "regression":
        for r, row in enumerate(rows, start=1):
            if not is_missing(row[t]) and number(row[t]) is None:
                raise CsvError("text_in_target", f"the target '{target}', row {r}: '{row[t]}' is not a number "
                               "(regression needs a numeric target)", column=target, row=r)
        if len(set(numeric)) < 2:
            raise CsvError("constant_target", f"the target '{target}' needs at least 2 distinct values, has "
                           f"{len(set(numeric))}", count=len(set(numeric)))
        return Table(features=features(), labels=np.array(numeric, dtype=np.float64),
                     feature_names=[header[c] for c in feature_cols], class_names=[], dropped=dropped)
    if all(v is not None for v in numeric):
        names: dict[float, str] = {}
        for v, text_value in zip(numeric, values):
            names.setdefault(v, text_value)
        order = sorted(names)
        class_names = [names[v] for v in order]
        index = {v: i for i, v in enumerate(order)}
        labels = [index[v] for v in numeric]
    else:
        class_names = sorted(set(values), key=_codepoints)
        index = {v: i for i, v in enumerate(class_names)}
        labels = [index[v] for v in values]
    if len(class_names) > MAX_CLASSES:
        raise CsvError("too_many_classes", f"the target '{target}' has {len(class_names)} distinct values, at most "
                       f"{MAX_CLASSES} classes are possible (a numeric target with many values is regression)",
                       count=len(class_names))
    if len(class_names) < 2:
        raise CsvError("too_few_classes", f"the target '{target}' needs at least 2 classes, has {len(class_names)}",
                       count=len(class_names))

    return Table(features=features(), labels=np.array(labels, dtype=np.int64),
                 feature_names=[header[c] for c in feature_cols], class_names=class_names, dropped=dropped)
