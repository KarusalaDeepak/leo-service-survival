"""Generate manuscript tables from executed, hash-recorded summaries."""
from review_common import ROOT
import pandas as pd
import shutil

BASE=ROOT.parents[1]
SOURCE=BASE/'latex code for papers/source'
RESULT=ROOT/'results/reviewer_experiments_2026-12-13'
NAMES={'geometry_edf':'Geometry EDF','link_edf':'Budget EDF','link_priority':'Budget priority',
       'caed':'Immediate CAED/CRR','rolling_nominal':'Rolling, nominal service','rolling_recent':'Rolling, population rate',
       'rolling_isotonic':'Rolling, individualized isotonic','rolling_milp':'Rolling, slot MILP'}

def interval(row,digits=3):
    return f"${row.estimate:+.{digits}f}$ $[{row.low:+.{digits}f},{row.high:+.{digits}f}]$"

def main():
    means=pd.read_csv(RESULT/'summary/primary_means.csv')
    contrasts=pd.read_csv(RESULT/'summary/primary_contrasts.csv')
    anchor=means[means.scenario.eq('anchor')].set_index('arm')
    rows=[]
    for name in NAMES:
        a=anchor.loc[name]
        rows.append(f"{NAMES[name]} & {a.completed:.3f} & {a.high_completed:.3f} & {a.delivered_percent:.3f} & {a.high_delivered_percent:.3f}\\\\")
    maintex=r'''\begin{table*}[t]
\caption{Orbital-contact anchor: means over eight generated workloads crossed with four episode assignments. All 100 requests are downlink-ready; percentages use all requested bytes. No row represents a field mission.}
\label{tab:orbitalanchor}\centering\small
\begin{tabular}{@{}lrrrr@{}}\toprule
Controller & Completed / 100 & High-priority completed & Delivered bytes (\%) & High-priority bytes (\%)\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table*}
'''
    (SOURCE/'review_anchor_table.tex').write_text(maintex)
    focal=contrasts[(contrasts.scenario=='anchor')&contrasts.adjusted_family_four]
    focusrows=[]
    for ref in ['rolling_nominal','rolling_recent']:
        for metric,label in [('completed','Completed requests'),('high_completed','High-priority completed'),
                             ('delivered_percent','Delivered bytes (pp)'),('high_delivered_percent','High-priority bytes (pp)')]:
            row=focal[(focal.reference==ref)&(focal.metric==metric)].iloc[0]
            focusrows.append(f"{NAMES[ref]} & {label} & {interval(row)}\\\\")
    supp=r'''\begin{center}\small
\inlinecaption{Anchor forecast contrasts: isotonic minus the named comparator. Each comparator has its own Bonferroni-adjusted four-outcome 95\% family.}{tab:reviewfocal}
\begin{tabular}{@{}llr@{}}\toprule Comparator & Outcome & Difference [simultaneous interval]\\\midrule
'''+ '\n'.join(focusrows)+r'\bottomrule\end{tabular}\end{center}'
    for metric,label in [('completed','Completed requests'),('delivered_percent','Delivered requested bytes (percentage points)')]:
        supp+='\n'+r'\begin{center}\small'+'\n'+r'\inlinecaption{'+label+r': orbital-setting sensitivities. Pointwise 95\% intervals outside the anchor; no adjustment across settings.}{tab:review'+metric.replace('_','')+'}\n'
        supp+=r'\begin{tabular}{@{}lrr@{}}\toprule Setting & Isotonic minus nominal service & Isotonic minus recent rate\\\midrule'+'\n'
        for cfg in means.scenario.unique():
            subset=contrasts[(contrasts.scenario==cfg)&(contrasts.metric==metric)&(contrasts.candidate=='rolling_isotonic')]
            a=subset[subset.reference=='rolling_nominal'].iloc[0];b=subset[subset.reference=='rolling_recent'].iloc[0]
            supp+=cfg.replace('_',' ')+f' & {interval(a)} & {interval(b)}\\\\\n'
        supp+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    sc=pd.read_csv(RESULT/'summary/sensitivity_contrasts.csv')
    supp+=r'''\begin{center}\small
\inlinecaption{ACK-delay and residual-service sensitivity: isotonic minus nominal rolling, sixteen paired cases per row. Pointwise 95\% intervals; the zero-delay, zero-residual row reuses the matching sixteen primary cases.}{tab:reviewack}
\begin{tabular}{@{}rrrr@{}}\toprule Residual fraction & ACK delay (s) & Completed requests & Delivered bytes (pp)\\\midrule
'''
    for rho in [0.,.25,.5,.75]:
        for delay in [0.,5.]:
            part=sc[sc.rho.eq(rho)&sc.ack_delay.eq(delay)&sc.law.eq('ipcw')&sc.world.eq('replay')]
            a=part[part.metric=='completed'].iloc[0];b=part[part.metric=='delivered_percent'].iloc[0]
            supp+=f'{rho:.2f} & {delay:.0f} & {interval(a)} & {interval(b)}\\\\\n'
    supp+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    supp=supp.replace(r'\begin{center}\small',r'\begin{center}\begin{minipage}{\linewidth}\centering\small').replace(r'\end{center}',r'\end{minipage}\end{center}')
    (SOURCE/'review_geometry_tables.tex').write_text(supp)
    support=pd.read_csv(RESULT/'forecast_diagnostics/weight_support.csv')
    orig=pd.read_csv(RESULT/'forecast_diagnostics/original_cohort_weight_support.csv')
    diagnostics=r'''\begin{center}\small
\inlinecaption{Censoring-weight support at sixty minutes. Effective size is $(\sum w)^2/\sum w^2$ among known outcomes; it is not a count of independent episodes.}{tab:reviewweights}
\begin{tabular}{@{}lrrrrr@{}}\toprule Cohort & Episodes & Known & Failures & Maximum weight & Effective size\\\midrule
'''
    subset=pd.concat([orig[orig.horizon_minutes.eq(60)],support[support.horizon_minutes.eq(60)&support.scope.isin(['all383','site:uos-rz','site:utwente'])]])
    for _,r in subset.iterrows():diagnostics+=f'{r.scope} & {r.episodes} & {r.known} & {r.failures} & {r.weight_max:.3f} & {r.effective_n:.1f}\\\\\n'
    diagnostics+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    envelope=pd.read_csv(RESULT/'forecast_diagnostics/envelope_effects.csv')
    diagnostics+=r'''\begin{center}\small
\inlinecaption{Running-minimum envelope: separately mapped curves before enforcing time monotonicity versus final curves. Gap is observed minus predicted survival. No strict pairwise rank reversal is found; ties can change.}{tab:reviewenvelope}
\begin{tabular}{@{}rrrrrr@{}}\toprule Horizon (min) & Changed episodes & Brier before & Brier after & Gap after (pp) & Pairs tied/untied\\\midrule
'''
    for _,r in envelope.iterrows():diagnostics+=f'{int(r.horizon_minutes)} & {int(r.changed_predictions)} & {r.brier_before:.6f} & {r.brier_after:.6f} & {100*r.weighted_gap_after:.3f} & {int(r.pairs_tied_or_untied)}\\\\\n'
    diagnostics+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    cap=pd.read_csv(RESULT/'forecast_diagnostics/original_cohort_weight_sensitivity.csv')
    later=pd.read_csv(RESULT/'forecast_diagnostics/weight_cap_and_site_metrics.csv')
    diagnostics+=r'''\begin{center}\small
\inlinecaption{Sixty-minute weight-cap sensitivity. Unnormalized IPCW Brier uses the cohort size in its denominator. Truncated weights change that estimator; they do not restore missing trajectories.}{tab:reviewcaps}
\begin{tabular}{@{}llrr@{}}\toprule Cohort / model & Weight cap & IPCW Brier & Normalized Brier\\\midrule
'''
    for df,scope,method in [(cap,'original821','frozen_logistic'),(later,'all383','continuous_isotonic')]:
        for _,r in df[df.scope.eq(scope)&df.method.eq(method)&df.horizon_minutes.eq(60)].iterrows():
            label='none' if r.cap=='none' else f'{float(r.cap):.3f}'
            diagnostics+=f'{scope} / '+('frozen' if method=='frozen_logistic' else 'isotonic')+f' & {label} & {r.weighted_brier:.6f} & {r.normalized_brier:.6f}\\\\\n'
    diagnostics+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    diagnostics=diagnostics.replace(r'\begin{center}\small',r'\begin{center}\begin{minipage}{\linewidth}\centering\small').replace(r'\end{center}',r'\end{minipage}\end{center}')
    (SOURCE/'review_diagnostic_tables.tex').write_text(diagnostics)
    shutil.copyfile(RESULT/'summary/geometry_forecast_contrast.pdf',SOURCE/'figures/geometry_forecast_contrast.pdf')
    print('Generated main and supplementary tables from executed summaries')

if __name__=='__main__':main()
