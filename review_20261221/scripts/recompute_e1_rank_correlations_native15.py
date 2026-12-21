"""Recompute E1 rank associations using native 15-s SPACE utility."""
import pandas as pd
from scipy.stats import kendalltau,spearmanr
from review_common import ROOT

BASE=ROOT/'results/space_measured_bridge_20261216_v2'
def main():
    d=pd.read_csv(BASE/'e1_native15_metrics.csv')
    rows=[]
    for assignment,g in d.groupby('assignment'):
        p=g.pivot(index='key',columns='model',values='utility_s')
        geo=g.drop_duplicates('key').set_index('key').duration_s
        pairs=(('geometry','assumed',geo,p['assumed']),
               ('geometry','measured_frozen',geo,p['measured_frozen']),
               ('assumed','measured_frozen',p['assumed'],p['measured_frozen']),
               ('assumed','measured_isotonic',p['assumed'],p['measured_isotonic']))
        for left,right,x,y in pairs:
            rows.append(dict(assignment=assignment,left=left,right=right,
                spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic)))
    out=pd.DataFrame(rows);out.to_csv(BASE/'e1_rank_correlations_native15.csv',index=False)
    print(out.groupby(['left','right'])[['spearman','kendall']].mean().to_string())
if __name__=='__main__':main()
