"""Launch Astra's upstream inference script with its legacy import shims."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SHIMS = ROOT / "code_release" / "baselines" / "shims"
ASTRA = ROOT / "third_party" / "Astra"

sys.path[:0] = [str(SHIMS), str(ASTRA)]

import astra_sitecustomize  # noqa: F401,E402
import astra_modelscope  # noqa: E402

sys.modules["modelscope"] = astra_modelscope
runpy.run_path(str(ASTRA / "scripts" / "infer_demo.py"), run_name="__main__")
