import pandas as pd, numpy as np
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.proportion import proportion_confint as pc
M=pd.read_csv('pares_ob.csv')
O=pd.read_csv('ob_coorte.csv.gz'); O['ob']=O['ob'].astype(str).str.lower().eq('true')
def summ(M,lab):
    c=M[M.case==1]; k=M[M.case==0]
    km=k.groupby('set')[['n_esc','ip5']].mean(); cc=c.set_index('set')
    d=cc.n_esc-km.n_esc
    se=(c.ip5>=3).mean(); sp=(k.ip5<3).mean()
    a=pc(int((c.ip5>=3).sum()),len(c),method='wilson'); b=pc(int((k.ip5<3).sum()),len(k),method='wilson')
    m=ConditionalLogit(M.case,np.log2(M[['n_esc']]),groups=M.set).fit(disp=0)
    orr=np.exp(m.params.iloc[0]); ci=np.exp(m.conf_int().iloc[0].values)
    pairs=k.merge(c[['set','n_esc']],on='set',suffixes=('','_c'))
    auc=(pairs.n_esc_c>pairs.n_esc).mean()+0.5*(pairs.n_esc_c==pairs.n_esc).mean()
    print(f"{lab}: conj {M.set.nunique()} casos {len(c)} ctrl {len(k)} tit {c.tit.nunique()} | med esc {c.n_esc.median()} vs {k.n_esc.median()} | med ip5 {c.ip5.median()} vs {k.ip5.median()} | caso>ctrl {(d>0).mean():.3f} empate {(d==0).mean():.3f} | sens {se:.3f} [{a[0]:.3f};{a[1]:.3f}] esp {sp:.3f} [{b[0]:.3f};{b[1]:.3f}] | OR {orr:.3f} [{ci[0]:.3f};{ci[1]:.3f}] | AUC {auc:.3f} | wilcoxon p {stats.wilcoxon(d[d!=0]).pvalue:.2e}")
summ(M,'Todos')
summ(M[M.set.isin(M[(M.case==1)&(M.ob_ds==1)].set)],'Primarias')
summ(M[M.set.isin(M[(M.case==1)&(M.ob_ds!=1)].set)],'Secundarias')
summ(M[M.set.isin(M[(M.case==1)&(M.ano<=2010)].set)],'2001-2010')
# cohort-level PPV
S=O[(O.ano>=2001)&(O.ano<=2016)]
prev=S.ob.mean(); sens=(S[S.ob].ip5>=3).mean(); fp=(S[~S.ob].ip5>=3).mean()
ppv=(S.ob&(S.ip5>=3)).sum()/(S.ip5>=3).sum(); npv=((~S.ob)&(S.ip5<3)).sum()/(S.ip5<3).sum()
print('coorte originadoras',len(S),'prev',round(prev,3),'sens',round(sens,3),'esp',round(1-fp,3),'VPP',round(ppv,3),'VPN',round(npv,3))
# distribution ip5 levels cases vs controls
print(pd.crosstab(M.case,M.ip5,normalize='index').round(3))
print('ctrl per set', M[M.case==0].groupby('set').size().value_counts().to_dict())
print('anos casos',M[M.case==1].ano.min(),M[M.case==1].ano.max())
print('top titulares',M[M.case==1].tit.value_counts().head(8).to_dict())
