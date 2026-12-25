"""The LENS runner must import and show CLI help without private data."""
import importlib.util
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_lens_multiregion_external_check.py'

def test_help_from_unrelated_working_directory(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), '--help'], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--data' in result.stdout and '--verify-against' in result.stdout

def test_public_dependencies_resolve():
    spec = importlib.util.spec_from_file_location('lens_portable_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._ADAPTER_PATH.is_file()
    assert module.MODEL_PATH.is_file()
    assert module.sha256(module.MODEL_PATH) == '839289c280ec82d5bed138728e4e4456eaa2b805b687e498066422b4a75658af'
