"""Input identity must not depend on provider encoding of Osnabrueck."""
import ast
import hashlib
from pathlib import Path
import pytest


def resolver():
    source = Path(__file__).resolve().parents[1] / 'scripts/run_wetlinks_terminal_holdout.py'
    tree = ast.parse(source.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'sha', 'resolve_inputs'}]
    ns = dict(Path=Path, hashlib=hashlib,
              INPUT_HASHES={site: hashlib.sha256(site.encode()).hexdigest()
                            for site in ['Enschede', 'Osnabrueck']})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), ns)
    return ns['resolve_inputs']


@pytest.mark.parametrize('name', ['Osnabrueck', 'Osnabr++ck', 'Osnabrück'])
def test_provider_spellings(tmp_path, name):
    (tmp_path/'analysis_data_Enschede.csv').write_bytes(b'Enschede')
    other = tmp_path/f'analysis_data_{name}.csv'
    other.write_bytes(b'Osnabrueck')
    assert resolver()(tmp_path)['Osnabrueck'] == other


def test_changed_bytes_rejected(tmp_path):
    (tmp_path/'analysis_data_Enschede.csv').write_bytes(b'Enschede')
    (tmp_path/'analysis_data_Osnabrueck.csv').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hashes'):
        resolver()(tmp_path)


def test_duplicate_source_rejected(tmp_path):
    for name in ['Enschede', 'Osnabrueck']:
        (tmp_path/f'analysis_data_{name}.csv').write_bytes(b'Enschede')
    with pytest.raises(ValueError, match='hashes'):
        resolver()(tmp_path)
