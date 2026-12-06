# SEC Chromatogram Tools

[![tests](https://github.com/rayliulhr/sec-chromatogram-tools/actions/workflows/tests.yml/badge.svg)](https://github.com/rayliulhr/sec-chromatogram-tools/actions/workflows/tests.yml)

A small, tested Python library and command-line tool (`secchrom`) for analytical and preparative **size-exclusion chromatography (SEC)** runs exported from ÄKTA systems running UNICORN:

- **Parse** UNICORN text curve exports (UV 280/260 nm, conductivity, fraction and injection marks, run-log phases; UTF-16 or UTF-8; tab, comma or semicolon with decimal commas). Checked on a real public ÄKTA SEC export (see [below](#check-on-a-real-public-export)).
- **Baseline correction**: asymmetric least squares (ALS), noise-bias corrected, or a straight line through protein-free windows.
- **Peak detection and integration**: valley drop lines, **shoulder detection** from curvature, and optional **EMG deconvolution** of overlapping peaks with a misfit warning when peaks are not single species.
- **Column calibration**: log10(MW) vs Kav = (Ve − V0)/(Vt − V0) from a standards run or a table.
- **Per peak**: apparent MW, **oligomeric-state call** with a confidence flag, A260/A280 ratio, mass (with an extinction coefficient), and the fractions it spans.
- **Purity**: monomer %, aggregate %, and HMW / main / LMW % relative to the main peak.
- **Plots**: the chromatogram with baseline, shaded peaks, labels, conductivity, V0/Vt and fraction marks, plus the calibration plot.

![Synthetic run](examples/output/sample_chromatogram.png)

*Synthetic run: void aggregate, dimer and monomer. All data in this repository are simulated (see [Data](#data)).*

## Install

```bash
git clone https://github.com/rayliulhr/sec-chromatogram-tools
cd sec-chromatogram-tools
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest
```

Requires Python ≥ 3.10, numpy, scipy, pandas and matplotlib.

## Command line

```bash
# synthetic demo files (UNICORN layout) with their ground truth
secchrom simulate demo/

# what is in an export?
secchrom info demo/synthetic_sample_run.csv

# calibrate: standards.csv has name,mw_da (add ve_ml to skip peak finding)
secchrom calibrate demo/synthetic_standards_run.csv --standards demo/standards.csv \
    --v0 8.8 --vt 24.0 --out calibration.json --plot calibration.png

# analyse a protein run
secchrom analyze demo/synthetic_sample_run.csv --calibration calibration.json \
    --monomer-mw 52000 --integration fit --out results/

# straight baseline through protein-free windows instead of ALS
secchrom analyze my_run.csv --window 6 22 --baseline linear --anchors 3 7.5 --anchors 21.5 22.6
```

`analyze` writes `<run>_peaks.csv` (one row per peak), `<run>_summary.json` and `<run>_chromatogram.png`. Add `--ext-coeff` (A280 of 1 mg/mL, 1 cm) and `--pathlength-cm` (UV cell) to get mg per peak.

## Python

```python
from secchrom import read_unicorn, analyze, Calibration

run = read_unicorn("my_run.csv")
cal = Calibration.from_json("calibration.json")
res = analyze(run, calibration=cal, monomer_mw=52_000, integration="fit")
print(res.table[["apex_ml", "area_pct", "mw_app_kda", "call", "confident", "a260_a280", "fractions"]])
print(res.summary["monomer_pct"], res.summary["aggregate_pct"])
```

`python examples/run_example.py` runs the whole workflow (simulate → write → parse → calibrate → analyse → plot) and compares the result with the known truth.

## Methods

| Step | What is done |
|---|---|
| Parsing | Each curve is a (volume, value) column pair under a curve-name row and a units row (`ml`); an optional run-name row above them is ignored. Fraction labels, injection marks (often unlabelled) and run-log phases are kept as events. A UV curve without a wavelength is used as the 280 nm trace. |
| Baseline | ALS (Eilers & Boelens 2005) with stiffness set in mL (`smooth_ml`, default 4 mL). It is fitted to a lightly smoothed trace and then shifted by the median residual of the baseline points, because plain ALS on noisy data settles about 2 noise SDs too low (covered by a unit test). Dense exports are fitted on a 0.01 mL grid to keep the solve well conditioned, and with a peak window the fit uses only the window ± 2 mL, so injection transients do not bend it. Or: a straight line through user-given protein-free windows. |
| Detection | Savitzky-Golay smoothing; apexes need prominence ≥ 2 % of the tallest peak and ≥ 4× the noise of the smoothed trace. Shoulders are second-derivative minima away from any apex; the derivative window is matched to the main peak's FWHM, and the curvature threshold comes from the measured noise and the filter's gain. |
| Integration | `drop`: trapezoid area between valley drop lines (curvature maximum next to a shoulder) or the points where the signal returns to baseline. `fit`: each cluster of touching peaks is refitted as a sum of exponentially modified Gaussians with a shared tail. A noise-corrected misfit (% of cluster height) is reported, with a warning above 2 %. |
| Calibration | Linear least squares of log10(MW) on Kav; R², per-standard error and the MW range covered are stored in the JSON. |
| Oligomer call | ratio = MW_app / MW_monomer, rounded to the nearest n. `confident` means \|ratio − n\|/n ≤ 0.25. Apex within 0.3 mL of V0 → `void/aggregate` (no MW reported); ratio > 12.5 → `HMW aggregate`; ratio < 0.5 → `fragment/LMW`. |
| Purity | monomer % = area of peaks called monomer; aggregate % = everything larger (void, HMW and native oligomers alike). HMW/main/LMW % are also given relative to the largest peak, for proteins whose native state is not a monomer. |

## Validation against known ground truth

The tests and benchmark use simulated runs where the true elution volumes, areas and states are known.

**Unit tests (48, `pytest`)** cover parser round trips in three encodings and delimiters, plus hand-written files in the 2-row and 3-row header layouts and one copying the quirks of a real export. They check the ALS baseline against a known drift, its noise bias and densely sampled data, and Gaussian/EMG area, apex and FWHM recovery. They also cover shoulder detection, no false shoulders on tailing peaks, the fit-misfit warning, the linear-baseline CLI option, exact recovery of a known calibration line, oligomer calls, end-to-end purity against truth, and the CLI.

**Monte Carlo benchmark** (`python benchmarks/benchmark.py`, 275 simulated runs, ~1 min; [summary](benchmarks/results/benchmark_summary.md)). Each run has a void aggregate (1–10 % of monomer), a dimer (5–30 %) and a monomer of random MW (25–120 kDa). The grid crosses 3 noise levels (0.1 / 0.5 / 1.5 mAU) with 3 peak widths (monomer–dimer resolution Rs ≈ 1.17 / 0.92 / 0.73) × 25 replicates. The column is calibrated from a simulated standards run at the same noise.

| Subset | Runs | All 3 species found and called correctly | Monomer % abs. error, drop / fit (mean; max) | Monomer apparent-MW error (mean; max) |
|---|---|---|---|---|
| Rs ≥ 0.92, noise ≤ 0.5 mAU | 100 | 97 % | 1.37 / 0.44 points (3.68 / 1.40) | 0.37 %; 2.2 % |
| All globular runs | 225 | 81 % | 2.53 / 1.92 points (16.5 / 16.5) | 0.77 %; 4.9 % |
| Rs ≈ 0.73 only | 75 | 59 % | — | — |

What the benchmark shows:
- On reasonably resolved peaks, EMG fitting cuts the monomer-% error about 3-fold compared with drop lines, because a drop line under-counts the earlier, smaller peak.
- Every failure among the 225 globular runs was a **missed** minor species: 40 runs had 2 peaks and 3 runs had 1 peak, out of 3. These were dimers hidden under a broad monomer peak (Rs ≈ 0.73), or small void aggregates below the 4σ detection limit at 1.5 mAU noise. When the dimer is missed, its area is counted as monomer.
- **Shape matters more than the algorithm.** If a protein elutes as if it were 1.4× larger (elongated or disordered), the monomer is still the nearest state but is flagged `confident = False` in 25/25 runs. At 1.8× it is called a "dimer" with no warning (0/25 flagged). SEC alone cannot tell these cases apart; use SEC-MALS, AUC or mass photometry for absolute MW.

- The EMG misfit warning fired in 0 of 90 extra synthetic runs (worst misfit 1.2 %).

## Check on a real public export

The parser and pipeline were validated on one public UNICORN example export (not lab data): [`2018_0821SEC_detergentENaC.csv`](https://github.com/PlethoraChutney/Appia/blob/main/test-files/2018_0821SEC_detergentENaC.csv) from the `test-files` folder of the open-source [Appia](https://github.com/PlethoraChutney/Appia) project (UTF-16, tab, 3-row header, 27,197 UV points every 0.0008 mL). The file is not redistributed in this repository.
- All four curves (UV, conductivity, %B and a processed UV curve), 46 fraction marks, the injection mark and the three run-log phases were read correctly.
- The run exposed problems that synthetic data had not, all now fixed and covered by tests:
  - injection marks with empty labels were dropped;
  - the ALS solve was ill-conditioned at this sampling density;
  - an injection transient at 0–1 mL bent the baseline;
  - shoulder detection depended on the baseline method.
- Three regions were found (apexes 8.74, 12.95 and a shoulder at 15.28 mL). Drop-line area % moved by at most 1.3 points between the ALS and two linear baselines, because the trace has not returned to baseline by the end of the run.
- The EMG fit disagreed with drop lines (first region 23 % vs 14 %) and reported an 8.3 % misfit, so it warns. This broad, detergent-solubilised membrane-protein peak is not made of single EMG species. Use drop lines for such runs.
- No column calibration is available for that run, so no MW or oligomer calls were made on it.

## Data

**All data in this repository are synthetic**, generated by `secchrom/synthetic.py`:
- `data/synthetic_*_run.csv`: UNICORN-layout files.
- `examples/output/`: example results.
- `benchmarks/results/`: benchmark tables.

The column, elution volumes, noise and drift are invented. Standards use the nominal MWs printed for common commercial gel-filtration kits: thyroglobulin 670 kDa, γ-globulin 158 kDa, ovalbumin 44 kDa, myoglobin 17 kDa and vitamin B12 1.35 kDa. No instrument data and no unpublished lab data are included.

## Limitations

- **Parser validated on one public UNICORN example export** (not lab data; see above), plus synthetic and hand-written files. Other UNICORN versions, other languages or other export options may differ. UNICORN `.res`/`.zip` result files are not read (see [PyCORN](https://github.com/pyahmed/PyCORN)). It has not been run on lab instrument files.
- Apparent MW assumes globular proteins eluting like the standards. Glycosylation, elongated shape, disorder or column interactions shift it, sometimes silently (see benchmark).
- Calibration is a single straight line; elution outside the standards' range is extrapolated (`in_cal_range` column).
- Detection limits come from the simulation, not from a real instrument. They depend on peak width, noise and minor-species fraction, as shown in the benchmark.
- Peaks are integrated on UV 280 only, and area % equals mass % only if all species share an extinction coefficient, which holds for oligomers of one protein but not for contaminants.

## Roadmap

A **DYNAMICS export reader**, and validation of the parser on lab instrument files, are deferred until the FUS paper is public and the lab agrees to the use of the data. The planned follow-up then is to build the DYNAMICS reader and run that lab-data validation. The UNICORN text parser has been validated on one public example export, as described above. No lab or unpublished data is in this repository, and none will be added without that agreement.

## AI assistance

The code, tests and documentation were written with AI assistance (Anthropic's Claude) and reviewed by the author. Correctness is checked by the unit tests and Monte Carlo benchmark above against simulated data with known ground truth. CI runs the tests on every push.

## License

MIT, see [LICENSE](LICENSE).
