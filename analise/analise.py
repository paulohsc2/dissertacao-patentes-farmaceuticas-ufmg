# -*- coding: utf-8 -*-
"""
analise.py — análise da correlação entre tamanho da família e parâmetros de redação/qualidade.
Uso (Colab):  %run analise.py saida_coleta_v2/dados_familias.csv
Saída: saida_analise/*.csv e resumo impresso.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

ARQ = sys.argv[1] if len(sys.argv) > 1 else 'saida_coleta_v2/dados_familias.csv'
OUT = 'saida_analise'
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(ARQ, sep=';', decimal=',', dtype={'family_id': str})
amostra = d[d['grupo'] == 'amostra'].copy()
an = amostra[amostra['tem_texto_ingles'].astype(str).str.lower().isin(['true', '1'])].copy()
an = an[~an['parse_suspeito'].astype(str).str.lower().isin(['true', '1'])].copy()
for c in ['n_escritorios', 'n_reivindicacoes', 'n_independentes', 'palavras_reiv1', 'palavras_menor_indep',
          'n_cit_npl', 'n_cit_patentes', 'n_inventores', 'n_cpc_subclasses', 'carteira_titular', 'ano_prioridade',
          'cit_futuras_5a']:
    an[c] = pd.to_numeric(an[c], errors='coerce')
an = an.dropna(subset=['n_escritorios', 'n_reivindicacoes', 'n_independentes', 'palavras_reiv1',
                       'palavras_menor_indep', 'n_cit_npl', 'ano_prioridade'])
an = an[(an['n_reivindicacoes'] >= 1) & (an['palavras_reiv1'] >= 1)]

# país do titular (primeiro código informado)
def pais(x):
    c = str(x).split()[0] if isinstance(x, str) and x.strip() else ''
    if c == 'US':
        return 'EUA'
    if c == 'JP':
        return 'Japão'
    if c in {'DE', 'FR', 'GB', 'CH', 'NL', 'SE', 'DK', 'BE', 'IT', 'ES', 'AT', 'FI', 'IE', 'NO', 'IL'}:
        return 'Europa e Israel'
    if c in {'CN', 'KR', 'TW', 'IN', 'SG', 'AU', 'CA'}:
        return 'Outros grandes depositantes'
    return 'Outros ou não informado' if c else 'Outros ou não informado'


an['pais_titular'] = an['paises_titulares'].map(pais)
an['estendida'] = (an['n_escritorios'] >= 2).astype(int)
an['tipo_reiv1'] = an['tipo_reiv1'].fillna('outro')
cpc4 = an['cpc_principal'].astype(str).str[:4]
an['cpc_principal_no_campo'] = (cpc4.isin(['A61K', 'C07G', 'C07K', 'C12M', 'C12N', 'C12P', 'C12Q', 'C12R', 'C12S'])
                                & ~an['cpc_principal'].astype(str).str.startswith('A61K8/'))
an['faixa'] = pd.cut(an['n_escritorios'], [0, 1, 4, 9, np.inf], labels=['1', '2 a 4', '5 a 9', '10 ou mais'])
an['log2_pal1'] = np.log2(an['palavras_reiv1'])
an['log2_palmin'] = np.log2(an['palavras_menor_indep'].clip(lower=1))
an['log2_nreiv'] = np.log2(an['n_reivindicacoes'])
an['log2_nind'] = np.log2(an['n_independentes'].clip(lower=1))
an['log2_npl1'] = np.log2(an['n_cit_npl'] + 1)
an['log2_carteira1'] = np.log2(an['carteira_titular'].fillna(0) + 1)
an['log2_inv1'] = np.log2(an['n_inventores'].fillna(0) + 1)
an['ano'] = an['ano_prioridade'].astype(int).astype(str)
res = {'n_populacao': int(pd.to_numeric(amostra['n_populacao'], errors='coerce').dropna().iloc[0]),
       'n_amostra': int(len(amostra)),
       'n_texto': int(amostra['tem_texto_ingles'].astype(str).str.lower().isin(['true', '1']).sum()),
       'n_analisadas': int(len(an)),
       'mediana_escritorios': float(an['n_escritorios'].median())}

# 1) medianas por faixa
VARS = ['n_reivindicacoes', 'n_independentes', 'palavras_reiv1', 'palavras_menor_indep', 'n_cit_npl']
med = an.groupby('faixa', observed=True)[VARS].median()
med.insert(0, 'familias', an.groupby('faixa', observed=True).size())
med.to_csv(f'{OUT}/medianas.csv', sep=';', decimal=',')

# 2) Spearman com IC (Fisher)
rows = []
n = len(an)
for v in VARS:
    r, p = stats.spearmanr(an['n_escritorios'], an[v])
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    rows.append([v, r, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), p])
spear = pd.DataFrame(rows, columns=['variavel', 'rho', 'ic_inf', 'ic_sup', 'p'])
spear.to_csv(f'{OUT}/spearman.csv', sep=';', decimal=',', index=False)

# 3) tipo da 1ª reivindicação e cruzamento por faixa
tipos = an['tipo_reiv1'].value_counts()
tipos.to_csv(f'{OUT}/tipos.csv', sep=';')
cruz = pd.crosstab(an['tipo_reiv1'], an['faixa'], normalize='columns') * 100
cruz.to_csv(f'{OUT}/tipos_por_faixa.csv', sep=';', decimal=',')
med_tipo = an.groupby('tipo_reiv1')[['palavras_reiv1', 'n_escritorios']].median()
med_tipo.to_csv(f'{OUT}/medianas_por_tipo.csv', sep=';', decimal=',')

# 4) regressões
import statsmodels.formula.api as smf  # noqa: E402

REDACAO = 'log2_pal1 + log2_nreiv + log2_nind'
CONTROLES = ('C(ano) + C(tipo_reiv1, Treatment("composicao")) + C(tipo_titular, Treatment("nao_academico")) '
             '+ C(pais_titular, Treatment("EUA")) + log2_carteira1 + log2_inv1 + n_cpc_subclasses')
MODELOS = {
    'M1_nb_redacao': ('nb', f'n_escritorios ~ {REDACAO} + {CONTROLES}', an),
    'M2_nb_completo': ('nb', f'n_escritorios ~ {REDACAO} + log2_npl1 + {CONTROLES}', an),
    'M3_logit_completo': ('logit', f'estendida ~ {REDACAO} + log2_npl1 + {CONTROLES}', an),
    'M4_nb_cpc_principal': ('nb', f'n_escritorios ~ {REDACAO} + log2_npl1 + {CONTROLES}',
                            an[an['cpc_principal_no_campo']]),
    'M5_nb_menor_indep': ('nb', f'n_escritorios ~ log2_palmin + log2_nreiv + log2_nind + log2_npl1 + {CONTROLES}',
                          an),
}
coefs = []
for nome, (tipo, form, dados) in MODELOS.items():
    if tipo == 'nb':
        m = smf.negativebinomial(form, data=dados).fit(cov_type='HC1', maxiter=300, disp=0)
    else:
        m = smf.logit(form, data=dados).fit(cov_type='HC1', maxiter=300, disp=0)
    ci = m.conf_int()
    for v in m.params.index:
        if v.startswith('C(ano') or v == 'Intercept' or v == 'alpha':
            continue
        coefs.append([nome, v, m.params[v], np.exp(m.params[v]), np.exp(ci.loc[v, 0]), np.exp(ci.loc[v, 1]),
                      m.pvalues[v]])
    res[nome] = {'n': int(m.nobs), 'pseudo_r2': float(getattr(m, 'prsquared', np.nan)),
                 'alpha': float(m.params.get('alpha', np.nan)), 'llf': float(m.llf)}
cf = pd.DataFrame(coefs, columns=['modelo', 'variavel', 'coef', 'razao_exp', 'ic_inf', 'ic_sup', 'p'])
cf.to_csv(f'{OUT}/regressoes.csv', sep=';', decimal=',', index=False)
an.to_csv(f'{OUT}/base_analise.csv', sep=';', decimal=',', index=False)
with open(f'{OUT}/resumo.json', 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2)

pd.set_option('display.width', 220)
print('=====RESUMO=====')
print(json.dumps(res, ensure_ascii=False))
print('=====MEDIANAS=====')
print(med.to_string())
print('=====SPEARMAN=====')
print(spear.round(4).to_string(index=False))
print('=====TIPOS=====')
print(tipos.to_string())
print('=====TIPOS_FAIXA=====')
print(cruz.round(1).to_string())
print('=====MED_TIPO=====')
print(med_tipo.to_string())
print('=====REGRESSOES=====')
print(cf.round(4).to_string(index=False))
print('=====FIM=====')
