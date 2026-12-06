import numpy as np
import pytest

from secchrom import read_simple_csv, read_unicorn, write_unicorn
from secchrom.chromatogram import classify_curve
from secchrom.synthetic import sample_run

# A small hand-written file in the UNICORN paired-column layout (2-row header, tabs).
HANDMADE = (
    "Run1:10_UV1_280nm\t\tRun1:10_COND\t\tRun1:10_Fractions\t\n"
    "ml\tmAU\tml\tmS/cm\tml\t(Fractions)\n"
    "0.00\t1.0\t0.00\t15.1\t1.0\tA1\n"
    "0.50\t2.0\t0.50\t15.2\t2.0\tA2\n"
    "1.00\t5.0\t1.00\t15.3\t3.0\tWaste\n"
    "1.50\t3.0\t\t\t\t\n"
)


@pytest.mark.parametrize("name,unit,kind", [
    ("UV 1_280", "mAU", "uv280"),
    ("Run1:10_UV1_280nm", "mAU", "uv280"),
    ("UV 2_260", "mAU", "uv260"),
    ("UV", "mAU", "uv"),
    ("Cond", "mS/cm", "cond"),
    ("Cond %", "%", "other"),
    ("Conc B", "%B", "conc_b"),
    ("Fraction", "(Fractions)", "fraction"),
    ("Injection", "(Injections)", "injection"),
    ("System pressure", "MPa", "pressure"),
])
def test_classify_curve(name, unit, kind):
    assert classify_curve(name, unit) == kind


def test_handmade_two_row_header():
    ch = read_unicorn(HANDMADE)
    uv = ch.get("uv280")
    np.testing.assert_allclose(uv.x, [0, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(uv.y, [1, 2, 5, 3])
    assert ch.get("cond").x.size == 3  # shorter column, blank cells dropped
    assert ch.fractions == [(1.0, "A1"), (2.0, "A2"), (3.0, "Waste")]
    assert [f[0] for f in ch.fraction_intervals()] == ["A1", "A2"]
    assert ch.fraction_intervals()[1] == ("A2", 2.0, 3.0)


@pytest.mark.parametrize("kw", [
    dict(delimiter="\t", encoding="utf-16", run_name="Chrom.1"),
    dict(delimiter=",", encoding="utf-8", run_name=None),
    dict(delimiter=";", encoding="latin-1", run_name="Chrom.1", decimal_comma=True),
])
def test_roundtrip(tmp_path, kw):
    ch, _ = sample_run(seed=3)
    f = tmp_path / "run.csv"
    write_unicorn(ch, f, **kw)
    back = read_unicorn(f)
    for kind in ("uv280", "uv260", "cond"):
        a, b = ch.get(kind), back.get(kind)
        np.testing.assert_allclose(b.x, a.x, atol=1e-4)
        np.testing.assert_allclose(b.y, a.y, atol=1e-4)
    assert back.fractions == [(round(v, 4), lab) for v, lab in ch.fractions]
    assert back.injections == [0.0]


def test_bytes_input_and_bad_file():
    ch = read_unicorn(HANDMADE.encode("utf-16"))
    assert ch.has("uv280") and ch.has("cond")
    with pytest.raises(ValueError):
        read_unicorn("a\tb\n1\t2\n3\t4\n")


def test_simple_csv(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("volume,uv\n0,1\n0.5,2\n1,3\n")
    ch = read_simple_csv(f)
    np.testing.assert_allclose(ch.get("uv280").y, [1, 2, 3])


def test_akta_pure_style_three_row_header_utf16(tmp_path):
    # Layout as read by an independent public parser (UTF-16, tab, first row = run name,
    # then curve names, then units); includes the 'mAU (1 cm)' unit and a quoted
    # multi-line text cell. Hand-written, not an instrument file.
    text = (
        "Chrom.1\t\tChrom.1\t\tChrom.1\t\tChrom.1\t\n"
        "UV 1_280\t\tCond\t\tFraction\t\tRun Log\t\n"
        "ml\tmAU (1 cm)\tml\tmS/cm\tml\t(Fractions)\tml\t(Logbook)\n"
        "0.0\t0.5\t0.0\t15.0\t7.0\tA1\t0.0\t\"Method run\nstarted\"\n"
        "0.5\t0.7\t0.5\t15.0\t7.5\tA2\t\t\n"
        "1.0\t0.6\t\t\t8.0\tWaste\t\t\n"
    )
    f = tmp_path / "pure.csv"
    f.write_bytes(text.encode("utf-16"))
    ch = read_unicorn(f)
    assert ch.get("uv280").unit == "mAU (1 cm)"
    np.testing.assert_allclose(ch.get("uv280").y, [0.5, 0.7, 0.6])
    assert ch.get("cond").x.size == 2
    assert [lab for _, lab in ch.fractions] == ["A1", "A2", "Waste"]
    assert set(ch.curves) == {"UV 1_280", "Cond"}  # logbook text is not a curve


def test_real_export_quirks():
    # Quirks seen in a public UNICORN SEC export (Appia test-files): a UV curve without
    # a wavelength, unbracketed event units, an injection mark with an empty label,
    # logbook phases, and a second processed UV curve. Hand-written, values invented.
    text = (
        "Chrom.1\t\tChrom.1\t\tChrom.1\t\tChrom.1\t\tChrom.1\t\tChrom.1\t\n"
        "UV\t\tCond\t\tInjection\t\tRun Log\t\tFraction\t\tUV_CUT_TEMP@100,BASEM\t\n"
        "ml\tmAU\tml\tmS/cm\tml\tInjection\tml\tLogbook\tml\tFraction\tml\tmAU\n"
        "-0.007\t0.03\t-0.007\t19.2\t-0.0004\t\"\"\t-0.007\t\"Method Settings\"\t5.7\t2\t0.0\t0.0\n"
        "0.5\t0.10\t0.5\t19.3\t\t\t1.0\tElution\t6.5\t3\t0.5\t0.1\n"
        "1.0\t0.20\t\t\t\t\t\t\t7.2\tWaste\t\t\n"
    )
    ch = read_unicorn(text.encode("utf-16"))
    assert ch.get("uv280").name == "UV"  # first UV curve used when no wavelength is given
    assert ch.injections == [-0.0004]
    assert ch.events == [(-0.007, "Method Settings"), (1.0, "Elution")]
    assert [lab for _, lab in ch.fractions] == ["2", "3", "Waste"]
    assert len(ch.curves) == 3
