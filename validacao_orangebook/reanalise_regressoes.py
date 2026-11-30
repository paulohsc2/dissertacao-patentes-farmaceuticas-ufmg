import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
b=pd.read_csv('saida_analise/base_analise.csv',sep=';',decimal=',')
b['pais2']=b.pais_titular.where(~((b.pais_titular=='Europa e Israel')&b.paises_titulares.fillna('').str.startswith('IL')),'Outros grandes depositantes').replace({'Europa e Israel':'Europa'})
rhs=' ~ log2_pal1 + log2_nreiv + log2_nind + log2_npl1 + C(tipo_reiv1, Treatment("composicao")) + C(tipo_titular, Treatment("nao_academico")) + C(pais2, Treatment("EUA")) + log2_carteira1 + log2_inv1 + n_cpc_subclasses + C(ano)'
print(b.estendida.dtype, b.cpc_principal_no_campo.dtype, b.cpc_principal_no_campo.unique()[:3])
res={}
res['nb']=smf.negativebinomial('n_escritorios'+rhs,b).fit(disp=0,maxiter=300,cov_type='HC1')
res['lg']=smf.logit('estendida'+rhs,b).fit(disp=0,method='bfgs',maxiter=2000,cov_type='HC1')
s=b[b.cpc_principal_no_campo.astype(str).str.lower().isin(['true','1'])]
res['rb']=smf.negativebinomial('n_escritorios'+rhs,s).fit(disp=0,maxiter=300,cov_type='HC1')
rows=['log2_pal1','log2_nreiv','log2_nind','log2_npl1','C(tipo_titular, Treatment("nao_academico"))[T.academico]','C(tipo_titular, Treatment("nao_academico"))[T.misto]','C(pais2, Treatment("EUA"))[T.Europa]','C(tipo_reiv1, Treatment("composicao"))[T.composto]','C(tipo_reiv1, Treatment("composicao"))[T.forma_solida_sal]']
f=lambda x:f"{x:.3f}".replace('.',',')
for r in rows:
    out=[]
    for k in ['nb','lg','rb']:
        m=res[k]; e=np.exp(m.params[r]); ci=np.exp(m.conf_int().loc[r]); st='*' if m.pvalues[r]<0.05 else ''
        out.append(f"{f(e)}{st} ({f(ci[0])}–{f(ci[1])})")
    print(r[:45],' | '.join(out))
for k in res: print(k,int(res[k].nobs),round(res[k].prsquared,3))
for k in ['nb','lg','rb']: print(k,'p pal1',round(res[k].pvalues['log2_pal1'],3),'p nreiv',round(res[k].pvalues['log2_nreiv'],3))
