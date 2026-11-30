# -*- coding: utf-8 -*-
"""
robustez_ancora.py - verificações pedidas na 2.ª revisão crítica (nov. 2026):
 (a) viés do escritório/tipo da publicação-âncora na contagem de LNP;
 (b) condicionamento da amostra à presença nos EUA no modelo logístico.
Entrada: analise_v2/saida_analise/base_analise.csv (n = 7.900)
"""
import warnings, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings('ignore')
b = pd.read_csv('analise_v2/saida_analise/base_analise.csv', sep=';', decimal=',')
b['pais2'] = b.pais_titular.where(~((b.pais_titular == 'Europa e Israel') &
             b.paises_titulares.fillna('').str.startswith('IL')), 'Outros grandes depositantes').replace({'Europa e Israel': 'Europa'})
b['ano_g'] = np.where(b.ano_prioridade <= 2000, '<=2000', b.ano_prioridade.astype(int).astype(str))
b['anc'] = b.pub_ancora.str.extract(r'^([A-Z]{2})-\d+-([A-Z]\d?)$').agg('-'.join, axis=1)
print('tem_us (todas as familias):', b.tem_us.mean())
print('\nTipo da publicacao-ancora x faixa (n):'); print(pd.crosstab(b.anc, b.faixa_familia))
print('\nMediana e media de LNP por tipo de ancora x faixa:')
print(b.groupby(['anc', 'faixa_familia']).n_cit_npl.agg(['median', 'mean']).round(1).unstack())
print('\nFracao com LNP = 0 por tipo de ancora:'); print(b.groupby('anc').n_cit_npl.apply(lambda s: (s == 0).mean()).round(3))

RHS = (' ~ log2_pal1 + log2_nreiv + log2_nind + log2_npl1 + C(tipo_reiv1, Treatment("composicao"))'
       ' + C(tipo_titular, Treatment("nao_academico")) + C(pais2, Treatment("EUA"))'
       ' + log2_carteira1 + log2_inv1 + n_cpc_subclasses + C({ano}){extra}')
V = ['log2_pal1', 'log2_npl1', 'C(tipo_titular, Treatment("nao_academico"))[T.academico]']
def show(m, lab, extra_vars=()):
    e, ci, p = np.exp(m.params), np.exp(m.conf_int()), m.pvalues
    out = []
    for v in list(V) + list(extra_vars):
        if v in e: out.append(f"{v.split('[')[-1][:28]} {e[v]:.3f} ({ci.loc[v,0]:.3f}-{ci.loc[v,1]:.3f}) p={p[v]:.3g}")
    print(f"{lab} [n={int(m.nobs)}]:\n   " + '\n   '.join(out))

print('\n' + '=' * 90 + '\n(a) Vies da ancora')
for lab, d in [('Spearman, todas', b), ('Spearman, ancora WO-A1', b[b.anc == 'WO-A1']),
               ('Spearman, ancora WO (A1+A2)', b[b.anc.str.startswith('WO')]),
               ('Spearman, ancora US-A1', b[b.anc == 'US-A1'])]:
    r, p = stats.spearmanr(d.n_escritorios, d.n_cit_npl); print(f'{lab}: rho={r:.3f} p={p:.2g} n={len(d)}')
f = 'n_escritorios' + RHS.format(ano='ano', extra='')
show(smf.negativebinomial(f, b).fit(disp=0, maxiter=300, cov_type='HC1'), 'NB original')
f2 = 'n_escritorios' + RHS.format(ano='ano', extra=' + C(anc, Treatment("WO-A1"))')
m2 = smf.negativebinomial(f2, b).fit(disp=0, maxiter=300, cov_type='HC1')
show(m2, 'NB + dummies de tipo da ancora', [k for k in m2.params.index if 'anc' in k])
show(smf.negativebinomial(f, b[b.anc == 'WO-A1']).fit(disp=0, maxiter=300, cov_type='HC1'), 'NB so ancora WO-A1')
show(smf.negativebinomial(f, b[b.anc.str.startswith('WO')]).fit(disp=0, maxiter=300, cov_type='HC1'), 'NB so ancora WO')

print('\n' + '=' * 90 + '\n(b) Condicionamento aos EUA no logistico')
print('Composicao J=1:', b[b.n_escritorios == 1].escritorios.value_counts().to_dict())
print('Proporcao estendida por pais do titular:'); print(b.groupby('pais2').estendida.agg(['mean', 'size']).round(3))
fl = 'estendida' + RHS.format(ano='ano_g', extra='')
show(smf.logit(fl, b).fit(disp=0, maxiter=500, cov_type='HC1'), 'Logit original (anos<=2000 agrupados)')
us = b[b.pais2 == 'EUA']
fl_us = fl.replace(' + C(pais2, Treatment("EUA"))', '')
show(smf.logit(fl_us, us).fit(disp=0, maxiter=500, cov_type='HC1'), 'Logit so titulares dos EUA')
fl_np = fl.replace(' + C(pais2, Treatment("EUA"))', '')
m = smf.logit(fl_np, b).fit(disp=0, maxiter=500, cov_type='HC1')
show(m, 'Logit sem pais do titular'); print('   pseudo-R2', round(m.prsquared, 3))
f_us = 'n_escritorios' + RHS.format(ano='ano', extra='').replace(' + C(pais2, Treatment("EUA"))', '')
show(smf.negativebinomial(f_us, us).fit(disp=0, maxiter=300, cov_type='HC1'), 'NB so titulares dos EUA')

print('\n' + '=' * 90 + '\n(c) Complementos')
w = b[b.anc == 'WO-A1']
for v in ['palavras_reiv1', 'n_reivindicacoes', 'n_independentes', 'n_cit_npl']:
    r, p = stats.spearmanr(w.n_escritorios, w[v]); r2, _ = stats.spearmanr(b.n_escritorios, b[v])
    print(f'Spearman {v}: todas {r2:.3f} | WO-A1 {r:.3f} (IC95% {np.tanh(np.arctanh(r)-1.96/np.sqrt(len(w)-3)):.3f}-{np.tanh(np.arctanh(r)+1.96/np.sqrt(len(w)-3)):.3f})')
show(smf.logit(fl, w).fit(disp=0, maxiter=500, cov_type='HC1'), 'Logit so ancora WO-A1')
print('Medianas LNP por faixa, WO-A1:', w.groupby('faixa_familia').n_cit_npl.median().to_dict())
