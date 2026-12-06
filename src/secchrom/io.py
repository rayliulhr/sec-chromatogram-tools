"""Read and write ÄKTA / UNICORN text curve exports.

UNICORN (5, 6 and 7) can export curves as text (``.asc`` / ``.csv`` / ``.txt``).
Every curve occupies a pair of columns, volume then value, under a header of two or
three rows: an optional run-name row, a curve-name row and a units row (``ml`` in
the volume column). Event curves such as ``Fraction`` and ``Injection`` hold text
labels in their value column. Files are often UTF-16 with tabs; European locales
use ``;`` with decimal commas.

The reader below targets that layout. It was written from the format description
and is tested on synthetic files that mimic it, not on a real instrument file (see
README, Limitations).
"""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path

import numpy as np

from .chromatogram import Chromatogram, Curve, classify_curve

_VOLUME_UNITS = {"ml", "(ml)", "ml.", "milliliter", "min", "(min)"}


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    # UTF-16 without BOM: every other byte is NUL in ASCII text
    if raw[:200].count(b"\x00") > 40:
        return raw.decode("utf-16-le")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    counts = {d: sample.count(d) for d in ("\t", ";", ",")}
    return max(counts, key=counts.get)


def _to_float(cell: str, decimal_comma: bool) -> float:
    cell = cell.strip()
    if not cell:
        return np.nan
    if decimal_comma:
        cell = cell.replace(",", ".")
    try:
        return float(cell)
    except ValueError:
        return np.nan


def read_unicorn(path_or_text: str | os.PathLike | bytes) -> Chromatogram:
    """Parse a UNICORN curve export into a :class:`Chromatogram`.

    Accepts a path, raw bytes or the decoded text itself.
    """
    source = None
    if isinstance(path_or_text, bytes):
        text = _decode(path_or_text)
    elif isinstance(path_or_text, os.PathLike) or (
        isinstance(path_or_text, str) and "\n" not in path_or_text and Path(path_or_text).exists()
    ):
        source = str(path_or_text)
        text = _decode(Path(path_or_text).read_bytes())
    else:
        text = str(path_or_text)

    delim = _sniff_delimiter(text)
    decimal_comma = delim == ";"
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    rows = [r for r in rows if any(c.strip() for c in r)]

    unit_row = None
    for i, r in enumerate(rows[:10]):
        if r and r[0].strip().lower() in _VOLUME_UNITS:
            unit_row = i
            break
    if unit_row is None or unit_row == 0:
        raise ValueError("could not find the units row ('ml' in the first column)")

    units = rows[unit_row]
    names = rows[unit_row - 1]
    ncol = max(len(r) for r in rows)
    pad = lambda r: r + [""] * (ncol - len(r))  # noqa: E731
    units, names = pad(units), pad(names)
    data = [pad(r) for r in rows[unit_row + 1 :]]

    chrom = Chromatogram(source=source)
    col = 0
    while col < ncol - 1:
        if units[col].strip().lower() not in _VOLUME_UNITS:
            col += 1
            continue
        name = names[col].strip() or names[col + 1].strip() or f"curve_{col // 2 + 1}"
        unit = units[col + 1].strip()
        kind = classify_curve(name, unit)
        xs = [_to_float(r[col], decimal_comma) for r in data]
        vals = [r[col + 1] for r in data]
        if kind in {"fraction", "injection", "logbook"}:
            for xv, label in zip(xs, vals):
                if not np.isfinite(xv):
                    continue
                label = " ".join(label.split())
                if kind == "injection":
                    chrom.injections.append(xv)  # injection marks often have an empty label
                elif kind == "fraction" and label:
                    chrom.fractions.append((xv, label))
                elif kind == "logbook" and label:
                    chrom.events.append((xv, label))
        else:
            ys = [_to_float(v, decimal_comma) for v in vals]
            x, y = np.array(xs), np.array(ys)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 2:
                key = name
                k = 2
                while key in chrom.curves:
                    key = f"{name} ({k})"
                    k += 1
                chrom.curves[key] = Curve(name=name, unit=unit, x=x[ok], y=y[ok])
        col += 2

    chrom.fractions.sort()
    chrom.injections.sort()
    chrom.events.sort()
    if not chrom.curves:
        raise ValueError("no numeric curves found")
    return chrom


def read_simple_csv(path: str | os.PathLike, volume_col: str | int = 0, signal_col: str | int = 1,
                    name: str = "UV 1_280", unit: str = "mAU") -> Chromatogram:
    """Read a plain two-column (volume, signal) CSV with a header row."""
    import pandas as pd

    df = pd.read_csv(path, sep=None, engine="python")
    x = df.iloc[:, volume_col] if isinstance(volume_col, int) else df[volume_col]
    y = df.iloc[:, signal_col] if isinstance(signal_col, int) else df[signal_col]
    chrom = Chromatogram(source=str(path))
    chrom.curves[name] = Curve(name=name, unit=unit, x=x.to_numpy(float), y=y.to_numpy(float))
    return chrom


def write_unicorn(chrom: Chromatogram, path: str | os.PathLike, *, delimiter: str = "\t",
                  encoding: str = "utf-16", run_name: str | None = "Chrom.1",
                  decimal_comma: bool = False, precision: int = 4) -> None:
    """Write a chromatogram in the paired-column UNICORN text layout.

    Used to produce the synthetic example files and for round-trip tests.
    """
    cols: list[tuple[str, str, list[str], list[str]]] = []
    fmt = lambda v: (f"{v:.{precision}f}".replace(".", ",") if decimal_comma else f"{v:.{precision}f}")  # noqa: E731
    for c in chrom.curves.values():
        cols.append((c.name, c.unit, [fmt(v) for v in c.x], [fmt(v) for v in c.y]))
    if chrom.injections:
        cols.append(("Injection", "(Injections)", [fmt(v) for v in chrom.injections],
                     ["1"] * len(chrom.injections)))
    if chrom.fractions:
        cols.append(("Fraction", "(Fractions)", [fmt(v) for v, _ in chrom.fractions],
                     [lab for _, lab in chrom.fractions]))
    nrow = max(len(c[2]) for c in cols)
    out: list[list[str]] = []
    if run_name is not None:
        out.append(sum(([run_name, ""] for _ in cols), []))
    out.append(sum(([n, ""] for n, *_ in cols), []))
    out.append(sum((["ml", u] for _, u, *_ in cols), []))
    for i in range(nrow):
        row = []
        for _, _, xs, ys in cols:
            row += [xs[i], ys[i]] if i < len(xs) else ["", ""]
        out.append(row)
    buf = io.StringIO()
    csv.writer(buf, delimiter=delimiter, lineterminator="\r\n").writerows(out)
    Path(path).write_bytes(buf.getvalue().encode(encoding))
