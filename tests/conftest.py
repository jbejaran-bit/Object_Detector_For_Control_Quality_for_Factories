import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Repo layout is script-oriented: modules live under src/ and are imported
# as top-level packages (models.*, utils.*) when running from src/.
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "final_csv_exports"))
