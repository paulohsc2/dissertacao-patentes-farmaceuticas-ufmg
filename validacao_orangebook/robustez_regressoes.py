import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
b=pd.read_csv('saida_analise/base_analise.csv',sep=';',decimal=',')
il=b.paises_titulares.fillna('').str.split(r'[;, |]').str[0].eq('IL')
b['pais2']=b.pais_titular.where(~((b.pais_titular=='Europa e Israel')&b.paises_titulares.fillna('').str.startswith('IL')),'Outros grandes depositantes')
b['pais2']=b.pais2.replace({'Europa e Israel':'Europa'})
b['cpc4']=b.cpc_principal.str[:4]
base='n_escritorios ~ log2_pal1 + log2_nreiv + log2_nind + log2_npl1 + C(tipo_reiv1, Treatment("composicao")) + C(tipo_titular, Treatment("nao_academico")) + C({p}, Treatment("EUA")) + log2_carteira1 + log2_inv1 + n_cpc_subclasses + C(ano){x}'
def fit(df,f,lab):
    m=smf.negativebinomial(f,df).fit(disp=0,maxiter=200,cov_type='HC1')
    e=np.exp(m.params); ci=np.exp(m.conf_int())
    out={v:(round(e[v],3),round(ci.loc[v,0],3),round(ci.loc[v,1],3),m.pvalues[v]) for v in ['log2_pal1','log2_nreiv','log2_npl1','C(tipo_titular, Treatment("nao_academico"))[T.academico]']}
    print(lab,'n',int(m.nobs),'alpha',round(m.params['alpha'],3),'pseudoR2',round(m.prsquared,3)); 
    for k,v in out.items(): print('   ',k[:40],v)
    return m
m0=fit(b,base.format(p='pais_titular',x=''),'M2 original')
m1=fit(b,base.format(p='pais2',x=''),'M2 Israel separado')
print('   Europa', np.exp(m1.params['C(pais2, Treatment("EUA"))[T.Europa]']))
big=b.cpc4.value_counts(); b['cpc4g']=b.cpc4.where(b.cpc4.map(big)>=30,'outras')
m2=fit(b,base.format(p='pais2',x=' + C(cpc4g)'),'M2 + EF subclasse CPC')
s=b[~b.tipo_reiv1.isin(['outro'])]
fit(s,base.format(p='pais2',x=''),'sem tipo outro')
s=b[~b.tipo_reiv1.isin(['outro','metodo_outro','dispositivo_material'])]
fit(s,base.format(p='pais2',x=''),'sem tipos mais sujeitos a erro')
# poisson vs nb LR overdispersion
mp=smf.poisson(base.format(p='pais2',x=''),b).fit(disp=0)
print('LLF poisson',round(mp.llf,1),'NB',round(m1.llf,1),'LR',round(2*(m1.llf-mp.llf),1))
print('n cpc4g categorias',b.cpc4g.nunique(), 'IL n',(b.pais_titular=='Europa e Israel').sum()-(b.pais2=='Europa').sum())
print('faltantes', b[['log2_pal1','log2_nreiv','log2_npl1','tipo_reiv1','tipo_titular']].isna().sum().sum())
