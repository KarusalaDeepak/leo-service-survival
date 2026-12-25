"""Run a survivor-only control for the frozen SPACE-versus-geometry replay."""
from pathlib import Path
import importlib.util
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "support/frozen_r61/src/leo_service_survival/metrics.py"
package = types.ModuleType("leo_service_survival")
package.__path__ = [str(METRICS.parent)]
sys.modules["leo_service_survival"] = package
spec = importlib.util.spec_from_file_location("leo_service_survival.metrics", METRICS)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

import run_conservatism_frontier as runner


runner.OUT = runner.ROOT / "results/conservatism_frontier_20261217_v6_zero_event"
runner.TARGET_RATES = (0.0,)

if __name__ == "__main__":
    runner.main(workers=8, include_dose=False)
