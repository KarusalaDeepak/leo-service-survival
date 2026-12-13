"""Apply the unchanged paired analysis to the timestamped orbital rerun."""
from review_common import ROOT, dump, sha
import json
import pandas as pd
import summarize_review_experiments as summary
import review_horizon_followup as horizon

def main():
    run=ROOT/'results/orbit_refresh_20261213'
    dest=ROOT/'results/orbit_refresh_analysis_20261213'
    for part,count in [('primary',2560),('sensitivity',864)]:
        metadata=json.loads((run/part/'manifest.json').read_text())
        assert metadata['runs']==count
        assert metadata['protocol_sha256']==sha(run/'protocol.json')
    dest.mkdir(exist_ok=True)
    for name,target in [('geometry',run),('forecast_diagnostics',ROOT/'results/reviewer_experiments_2026-12-13/forecast_diagnostics')]:
        link=dest/name
        if not link.exists():link.symlink_to(target,target_is_directory=True)
        assert link.resolve()==target.resolve()
    summary.OUT=dest;summary.main()
    horizon.OUT=dest;horizon.main()
    original=json.loads((ROOT/'results/reviewer_experiments_2026-12-13/geometry/protocol.json').read_text())
    refresh=json.loads((run/'protocol.json').read_text())
    identical=['arms','assignments','configurations','horizon_seconds','inference','primary',
               'radio_budget','sample_step_seconds','sensitivity','sites','workloads']
    assert all(original[k]==refresh[k] for k in identical)
    dump(dest/'rerun_audit.json',dict(status='EXECUTED',identical_protocol_fields=identical,
         changed_inputs=['TLE snapshot','propagation date','resulting contact geometry and capacity-scaled workloads'],
         original_protocol_sha256=sha(ROOT/'results/reviewer_experiments_2026-12-13/geometry/protocol.json'),
         refreshed_protocol_sha256=sha(run/'protocol.json'),code_sha256=sha(__file__),
         inherited_analysis_sha256=sha(ROOT/'scripts/summarize_review_experiments.py'),
         inherited_horizon_audit_sha256=sha(ROOT/'scripts/review_horizon_followup.py')))

if __name__=='__main__':main()
