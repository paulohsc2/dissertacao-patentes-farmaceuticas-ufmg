import pandas as pd, numpy as np
from scipy import stats
rng=np.random.default_rng(2026)
A=pd.read_csv('ob_todas.csv.gz'); O=pd.read_csv('ob_coorte.csv.gz')
for d in (A,O):
    d['ob']=d['ob'].astype(str).str.lower().eq('true')
print('Coorte total',len(A),'OB',A.ob.sum(),'ds',(A.ob_ds==1).sum())
print(A.groupby('ob')[['n_esc','ip5']].describe().T.round(2))
print('OB por ano'); print(A[A.ob].ano.value_counts().sort_index().to_dict())
# originators cohort
O['alta']=O.ip5>=3
for per,(a,b) in {'2001-2010':(2001,2010),'2001-2016':(2001,2016)}.items():
    S=O[(O.ano>=a)&(O.ano<=b)]
    print('\n==',per,'orig',len(S),'OB',S.ob.sum(),'titulares',S.tit.nunique())
    print(S.groupby('ob')[['n_esc','ip5']].median())
    se=S[S.ob].alta.mean(); sp=1-S[~S.ob].alta.mean()
    print('sens ip5>=3',round(se,3),'esp',round(sp,3))
    print('AUC n_esc', round(stats.mannwhitneyu(S[S.ob].n_esc,S[~S.ob].n_esc).statistic/(S.ob.sum()*(~S.ob).sum()),3))
