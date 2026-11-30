import pandas as pd, numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit
rng=np.random.default_rng(2026)
O=pd.read_csv('ob_coorte.csv.gz'); O['ob']=O['ob'].astype(str).str.lower().eq('true')
O=O[(O.ano>=2001)&(O.ano<=2016)].reset_index(drop=True)
cases=O[O.ob]; ctrl=O[~O.ob]
g=ctrl.groupby(['tit','cpc4'])
rows=[]; used=set()
for i,cs in cases.sample(frac=1,random_state=2026).iterrows():
    try: pool=g.get_group((cs.tit,cs.cpc4))
    except KeyError: continue
    pool=pool[(abs(pool.ano-cs.ano)<=2)&(~pool.index.isin(used))]
    if len(pool)==0: continue
    pick=pool.sample(min(3,len(pool)),random_state=int(rng.integers(1e9)))
    used.update(pick.index)
    rows.append(dict(set=i,idx=i,case=1)); rows+= [dict(set=i,idx=j,case=0) for j in pick.index]
M=pd.DataFrame(rows).merge(O,left_on='idx',right_index=True)
M['l2esc']=np.log2(M.n_esc); M['alta']=(M.ip5>=3).astype(int)
nset=M.set.nunique(); print('sets',nset,'controls',(M.case==0).sum(),'titulares',M[M.case==1].tit.nunique())
c=M[M.case==1].set_index('set'); k=M[M.case==0].groupby('set')[['n_esc','ip5']].mean()
j=c[['n_esc','ip5','ob_ds','ano']].join(k,rsuffix='_c')
for v in ['n_esc','ip5']:
    d=j[v]-j[v+'_c']
    print(v,'case med',j[v].median(),'ctrl med',M[M.case==0][v].median(),
      'case>ctrl',round((d>0).mean(),3),'tie',round((d==0).mean(),3),'case<ctrl',round((d<0).mean(),3),
      'wilcoxon p',stats.wilcoxon(d[d!=0]).pvalue)
def cl(df,var,lab):
    m=ConditionalLogit(df.case,df[[var]],groups=df.set).fit(disp=0)
    b=m.params[var]; ci=m.conf_int().loc[var]
    print(lab,'OR',round(np.exp(b),3),'IC',np.round(np.exp(ci.values),3),'p',m.pvalues[var])
cl(M,'l2esc','CL log2 escritorios'); cl(M,'alta','CL ip5>=3')
# sensitivity / specificity in matched sample
for lab,cond in [('ip5>=3',M.ip5>=3),('n_esc>=10',M.n_esc>=10),('n_esc>=5',M.n_esc>=5)]:
    se=cond[M.case==1].mean(); sp=1-cond[M.case==0].mean()
    n1=(M.case==1).sum(); n0=(M.case==0).sum()
    from statsmodels.stats.proportion import proportion_confint as pc
    a=pc(int(cond[M.case==1].sum()),n1,method='wilson'); b=pc(int((~cond[M.case==0]).sum()),n0,method='wilson')
    print(lab,'sens',round(se,3),np.round(a,3),'esp',round(sp,3),np.round(b,3))
# AUC within matched sets (c statistic): prob case n_esc > random control in same set
pairs=M[M.case==0].merge(M[M.case==1][['set','n_esc']],on='set',suffixes=('','_case'))
auc=((pairs.n_esc_case>pairs.n_esc).mean()+0.5*(pairs.n_esc_case==pairs.n_esc).mean())
print('AUC pareado',round(auc,3))
# ds subgroup
for lab,sub in [('primarias ds=1',j[j.ob_ds==1]),('outras',j[j.ob_ds!=1])]:
    d=sub.n_esc-sub.n_esc_c
    print(lab,len(sub),'case med',sub.n_esc.median(),'ctrl mean med',round(sub.n_esc_c.median(),1),'case>ctrl',round((d>0).mean(),3),'p',stats.wilcoxon(d[d!=0]).pvalue)
# by period 2001-2010
sub=j[j.ano<=2010]; d=sub.n_esc-sub.n_esc_c
print('2001-2010',len(sub),'case>ctrl',round((d>0).mean(),3))
M.to_csv('pares_ob.csv',index=False)
