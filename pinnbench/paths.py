from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CONFIGS = ROOT / "configs"

for _p in (RESULTS, FIGURES):
    _p.mkdir(exist_ok=True)
