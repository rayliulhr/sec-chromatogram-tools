"""SEC Chromatogram Tools: size-exclusion chromatography analysis for ÄKTA/UNICORN exports."""
from .analysis import AnalysisResult, analyze
from .calibration import Calibration, fit_calibration, kav
from .chromatogram import Chromatogram, Curve
from .io import read_simple_csv, read_unicorn, write_unicorn
from .oligomer import call_oligomer
from .peaks import Peak, find_peaks, fit_peaks

__version__ = "0.1.0"

__all__ = [
    "AnalysisResult", "Calibration", "Chromatogram", "Curve", "Peak", "analyze",
    "call_oligomer", "find_peaks", "fit_calibration", "fit_peaks", "kav",
    "read_simple_csv", "read_unicorn", "write_unicorn",
]
