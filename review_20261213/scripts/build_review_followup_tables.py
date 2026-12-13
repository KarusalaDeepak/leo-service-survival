"""Generate manuscript tables from the executed, frozen-output follow-up."""
from review_common import ROOT, dump
from pathlib import Path
import pandas as pd
import importlib.util

def main():
    source=ROOT.parents[1]/'latex code for papers/source'
    folder=ROOT/'results/reviewer_experiments_2026-12-13/horizon_followup'
    df=pd.read_csv(folder/'horizon_metrics.csv')
    text=[r'\section*{S13. Contact-relevant forecast horizons and action feasibility}',
    r'This post-review diagnostic scores the same frozen predictions on the previously inspected 383-episode later update-evaluation cohort (380 episodes from calendar weeks 09--10 plus three merged from partial week 11). It changes no controller, forecast, workload or outcome. Brier is the original IPCW mean squared probability error; gap is weighted predicted minus observed survival (percentage points). AUC assesses ranking among outcomes known at that horizon, with the same censoring weights. Calibration slope is the unpenalized weighted logistic regression coefficient of outcome on forecast log odds, jointly fitted with an intercept for diagnosis only. Ideal slope is one. A constant forecast cannot identify a slope (---). Large short-horizon slopes can reflect few failures and very narrow forecast ranges; they are descriptive estimates, not reliable calibration guarantees.',
    r'\par\noindent\begin{minipage}{\linewidth}\begin{center}\small',r'\inlinecaption{Frozen forecast diagnostics at contact-relevant and longer horizons. Each horizon has 383 episodes. K/F/U denote known outcomes, known failures and unknown outcomes. F: frozen logistic; R: recent rate; L: forward-selected logistic; I: isotonic.}{tab:contacthorizons}',
    r'\begin{tabular}{rrrrrrrr}\toprule',r'Min & K/F/U & Model & Brier & Gap (pp) & Slope & AUC\\\midrule']
    names={'frozen_logistic':'F','recent_rate':'R','forward_logistic':'L','continuous_isotonic':'I'}
    for row in df.itertuples():
        slope='---' if pd.isna(row.slope) else f'{row.slope:.3f}'
        text.append(f'{row.minutes} & {row.known}/{row.failures}/{row.unknown} & {names[row.method]} & {row.brier:.6f} & {100*row.gap:.3f} & {slope} & {row.auc:.3f}'+r'\\')
    text += [r'\bottomrule\end{tabular}\end{center}\end{minipage}\par',
    r'Five-minute isotonic forecasts retain the frozen fallback; at ten and fifteen minutes the isotonic AUC is only 0.559 and 0.516. Improved long-horizon calibration is therefore not evidence of a strong short-pass ranking signal. Twenty minutes exceeds the maximum tested pass; thirty and sixty minutes diagnose forecast extrapolation within the measured service episode, not a feasible continuous orbital transmission.',
    r'The first differing action is compared only while both controllers still share the same realized history. Across 320 primary paired cases, 294 first differences retain the same time, job and contact and change duration; all 294 alternatives fit the remaining contact after ten-second setup. At the anchor this is 32 of 32 cases. Cases with a different initial job/contact or a changed action-list length are not counted as paired duration-only decisions. Later actions are history-dependent and are not treated as independent causal samples. The released action-level CSV retains both durations and remaining contact time.']
    source.joinpath('review_horizon_tables.tex').write_text('\n'.join(text)+'\n')
    spec=importlib.util.spec_from_file_location('geo',ROOT/'src/leo_service_survival/eo_geometry_extension.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    entries=module.read_tle(ROOT/'data/external/celestrak_geometry_extension/active.tle',40)
    import json
    protocol=json.loads((ROOT/'results/reviewer_experiments_2026-12-13/geometry/protocol.json').read_text())
    dump(folder/'orbital_provenance.json',dict(satellites=[dict(name=n,catalogue_id=int(a[2:7])) for n,a,b in entries],
        source='https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle',
        source_record_date='2026-11-06',original_download_timestamp=None,
        tle_sha256=protocol['tle_sha256'],contacts_sha256=protocol['contacts_sha256'],
        skyfield='1.53',sgp4='2.25',earth_model='WGS84',altitude_m=0,
        sites=protocol['sites'],propagation_start=protocol['start_utc'],
        timescale='Skyfield built-in',refraction=False))
    ids=', '.join(str(int(a[2:7])) for _,a,b in entries)
    source.joinpath('review_orbit_identifiers.tex').write_text(r'\paragraph{Exact orbital inputs.} The catalogue numbers, in selection order, are '+ids+'.\n'+
    r'The source is CelesTrak\textquotesingle s active-object GP endpoint\cite{celestrakgp}. The retained file is \texttt{active.tle}; its SHA-256 is '+r'\par\noindent{\scriptsize\ttfamily db58ce236dc16b87a26bd68c412d137297d5f3cd2ad4d8952aa95bed08bfac3e}\par'+
    r' The source record was written on 6 November 2026; a separate original download timestamp was not retained. Thus 5 November is the propagated UTC day, not a verified retrieval date. Skyfield 1.53 uses SGP4 2.25, its built-in timescale and WGS84 geodetic coordinates. All sites have zero ellipsoidal altitude. Elevation is the topocentric geometric angle above the local horizon, without atmospheric-refraction correction. Satellite operational availability, antenna tracking/pointing and slew, terrain masks, frequency licensing, mission access rights and time-varying weather attenuation are not enforced. Satellite names select candidate objects, not certified EO capability. The public generated contact table is pinned by SHA-256 \par\noindent{\scriptsize\ttfamily 35f976ecd9129278d4a159cd0a18a4833f1545801f42046618ad60d0ec151ddb}\par '+
    r'\begin{center}\small\begin{tabular}{lrrr}\toprule Site & Latitude & Longitude & Altitude (m)\\\midrule'+ '\n'+
    '\n'.join(f'{name} & {lat:.4f} & {lon:.4f} & 0'+r'\\' for name,lat,lon in [('Fairbanks',64.8378,-147.7164),('Kiruna',67.8558,20.2253),('Hyderabad',17.385,78.4867),('Canberra',-35.2809,149.13),('Svalbard',78.2298,15.4078),('Punta Arenas',-53.1638,-70.9171),('Hawaii',19.7297,-155.09),('Hartebeesthoek',-25.8897,27.6854)])+
    '\n'+r'\bottomrule\end{tabular}\end{center}'+'\n')

if __name__=='__main__':main()
