"""Recompute E1 rank associations using native 15-s SPACE utility."""
import pandas as pd
from scipy.stats import kendalltau,spearmanr
from review_common import ROOT

BASE=ROOT/'results/space_measured_bridge_20261216_v2'
def correlations(d):
    rows=[]
    for assignment,g in d.groupby('assignment'):
        p=g.pivot(index='key',columns='model',values='utility_s')
        if not g.groupby('key').duration_s.nunique().eq(1).all():
            raise ValueError("Inconsistent durations for a contact")
        geo=g.drop_duplicates('key').set_index('key').duration_s.loc[p.index]
        pairs=(('geometry','assumed',geo,p['assumed']),
               ('geometry','measured_frozen',geo,p['measured_frozen']),
               ('assumed','measured_frozen',p['assumed'],p['measured_frozen']),
               ('assumed','measured_isotonic',p['assumed'],p['measured_isotonic']))
        for left,right,x,y in pairs:
            rows.append(dict(assignment=assignment,left=left,right=right,
                spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic)))
    return pd.DataFrame(rows)

def main():
    # The public bundle contains only ranks, not episode identifiers or telemetry.
    if not (BASE/'e1_native15_metrics.csv').exists():
        public=ROOT/'results/e1'
        ranks=pd.read_csv(public/'contact_ranks.csv')
        d=ranks.melt(id_vars=['assignment','key','geometry'],var_name='model',
                     value_name='utility_s').rename(columns={'geometry':'duration_s'})
        out=correlations(d)
        pd.testing.assert_frame_equal(out, correlations(d.sample(frac=1,random_state=82)))
        pd.testing.assert_frame_equal(out,pd.read_csv(public/'e1_rank_correlations_native15.csv'))
        print(out.groupby(['left','right'])[['spearman','kendall']].mean())
        return
    for source, suffix in [('native15','_native15'), ('contact','')]:
        path=BASE/f'e1_{source}_metrics.csv'
        if not suffix and not path.exists():
            continue
        d=pd.read_csv(path)
        out=correlations(d)
        if suffix:
            ranks=d.pivot(index=['assignment','key'],columns='model',values='utility_s')
            ranks['geometry']=d.groupby(['assignment','key']).duration_s.first()
            ranks=ranks.groupby(level=0).rank(method='dense').astype(int).reset_index()
            ranks['key']=pd.factorize(ranks.key,sort=True)[0]
            ranks.to_csv(BASE/'contact_ranks.csv',index=False)
        pd.testing.assert_frame_equal(out, correlations(d.sample(frac=1,random_state=82)))
        out.to_csv(BASE/f'e1_rank_correlations{suffix}.csv',index=False)
        print(source, out.groupby(['left','right'])[['spearman','kendall']].mean().to_string())
if __name__=='__main__':main()
