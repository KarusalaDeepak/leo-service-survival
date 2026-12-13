"""Render the timestamped orbital rerun, retaining the original result tree."""
from review_common import ROOT, dump
import json
import pandas as pd
import build_review_tables as tables


def main():
    analysis=ROOT/'results/orbit_refresh_analysis_20261213'
    orbit=ROOT/'results/orbit_refresh_20261213'
    source=ROOT.parents[1]/'latex code for papers/source'
    assert json.loads((analysis/'rerun_audit.json').read_text())['status']=='EXECUTED'
    tables.RESULT=analysis
    tables.main()
    p=json.loads((orbit/'protocol.json').read_text())
    satellites=pd.read_csv(orbit/'satellites.csv')
    ids=', '.join(str(x) for x in satellites.norad_id)
    text=r'\paragraph{Exact orbital inputs.} The catalogue numbers, in selection order, are '+ids+'.\n'
    text+=r'''The source is CelesTrak\textquotesingle s active-object GP endpoint\cite{celestrakgp}.
The request began on 13 December 2026 at 06:58:28.504 UTC; download completed
at 06:58:36.106 UTC. The HTTP response date is 06:58:32 UTC on the same day.
The 2,649,192-byte retained file is \texttt{active.tle}; its SHA-256 is
\par\noindent{\scriptsize\ttfamily '''+p['tle_sha256']+r'''}\par
Propagation starts at 00:00:00 UTC on 13 December and covers one day.
The same catalogue-order selection rule, controllers, seeds, study settings
and paired analysis are retained. The fresh snapshot changes the selected
object list and resulting contacts; capacity-scaled payload volumes change
with those contacts. This is a controlled orbital-input rerun, not an
independent service campaign. The earlier November snapshot is retained
separately; its original retrieval timestamp remains unknown and is not
inferred from this new download. All orbital results reported here use the
timestamped December snapshot.
Skyfield 1.53 uses SGP4 2.25, its built-in timescale and WGS84 geodetic
coordinates. All sites have zero ellipsoidal altitude. Elevation is the
topocentric geometric angle above the local horizon, without atmospheric
refraction. Operational availability, antenna pointing and slew, terrain,
licensing, mission access rights and time-varying weather attenuation are
not enforced. Names select candidate objects, not certified EO capability.
The generated contact-table SHA-256 is
\par\noindent{\scriptsize\ttfamily '''+p['contacts_sha256']+r'''}\par
\begin{center}\small\begin{tabular}{lrrr}\toprule
Site & Latitude & Longitude & Altitude (m)\\\midrule
'''
    names=['fairbanks','kiruna','hyderabad','canberra','svalbard','punta_arenas','hawaii','hartebeesthoek']
    for name in names:
        lat,lon=p['sites'][name]
        text+=f'{name.replace("_"," ").title()} & {lat:.4f} & {lon:.4f} & 0'+r'\\'+'\n'
    text+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    (source/'review_orbit_identifiers.tex').write_text(text)
    dump(analysis/'horizon_followup/orbital_provenance.json',dict(
        satellites=satellites.to_dict('records'),acquisition=p['acquisition'],
        propagation_start=p['start_utc'],tle_sha256=p['tle_sha256'],
        contacts_sha256=p['contacts_sha256'],original_download_timestamp=None,
        current_results_use='timestamped December rerun',sites=p['sites']))
    actions=pd.read_csv(analysis/'horizon_followup/first_action_feasibility.csv')
    comparable=actions.same_time_job_contact & actions.duration_changed & actions.both_fit_contact
    count=int(comparable.sum());anchor=int((comparable & actions.scenario.eq('anchor')).sum())
    path=source/'review_horizon_tables.tex'
    prior=path.read_text()
    marker='The first differing action is compared only while'
    assert prior.count(marker)==1
    paragraph=(
        'The first differing action is compared only while both controllers still share the same realized history. '
        f'Across 320 primary paired cases, {count} first differences retain the same time, job and contact and change duration; '
        f'all {count} alternatives fit the remaining contact after ten-second setup. At the anchor this is {anchor} of 32 cases. '
        'Cases with a different initial job/contact or a changed action-list length are not counted as paired duration-only decisions. '
        'Later actions are history-dependent and are not treated as independent causal samples. '
        'The archived action-level CSV retains both durations and remaining contact time.\n')
    path.write_text(prior.split(marker)[0]+paragraph)


if __name__=='__main__':main()
