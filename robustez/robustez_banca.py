# -*- coding: utf-8 -*-
"""
robustez_banca.py - verificações de robustez pedidas na revisão crítica (nov. 2026).
Entradas: saida_analise/base_analise.csv (análise de correlação, n = 7.900)
          validacao_orangebook/pares_ob.csv (validação ampliada, 823 conjuntos)
Saída: impressa (salvar com  python robustez_banca.py > robustez_banca.txt)
"""
import warnings
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP

warnings.filterwarnings('ignore')
BASE = '../analise/base_analise.csv.gz'
PARES = '../validacao_orangebook/pares_ob.csv'
SEMENTE = 2026

b = pd.read_csv(BASE, sep=';', decimal=',')
b['pais2'] = b.pais_titular.where(~((b.pais_titular == 'Europa e Israel') &
                                    b.paises_titulares.fillna('').str.startswith('IL')),
                                  'Outros grandes depositantes').replace({'Europa e Israel': 'Europa'})
b['titular1'] = b.titulares.fillna('sem titular').str.split(';').str[0].str.strip()
b['ano_g'] = np.where(b.ano_prioridade <= 2000, '<=2000', b.ano_prioridade.astype(int).astype(str))

RHS = (' ~ log2_pal1 + log2_nreiv + log2_nind + log2_npl1 + C(tipo_reiv1, Treatment("composicao"))'
       ' + C(tipo_titular, Treatment("nao_academico")) + C(pais2, Treatment("EUA"))'
       ' + log2_carteira1 + log2_inv1 + n_cpc_subclasses + C({ano})')
ACAD = 'C(tipo_titular, Treatment("nao_academico"))[T.academico]'
VARS = ['log2_pal1', 'log2_nreiv', 'log2_npl1', ACAD]
NOMES = {'log2_pal1': 'palavras 1a reiv.', 'log2_nreiv': 'n. reivindicacoes',
         'log2_npl1': 'LNP+1', ACAD: 'titular academico'}


def linha(m, lab):
    e, ci, p = np.exp(m.params), np.exp(m.conf_int()), m.pvalues
    txt = ' | '.join(f"{NOMES[v]} {e[v]:.3f} ({ci.loc[v, 0]:.3f}-{ci.loc[v, 1]:.3f}) p={p[v]:.3g}" for v in VARS)
    print(f"{lab} [n={int(m.nobs)}]: {txt}")


print('=' * 100)
print('1. Binomial negativa: erros-padrao robustos (HC1) x agrupados por titular')
f_nb = 'n_escritorios' + RHS.format(ano='ano')
m_hc = smf.negativebinomial(f_nb, b).fit(disp=0, maxiter=300, cov_type='HC1')
linha(m_hc, 'HC1 (original)')
grp = pd.factorize(b.titular1)[0]
m_cl = smf.negativebinomial(f_nb, b).fit(disp=0, maxiter=300, cov_type='cluster', cov_kwds={'groups': grp})
linha(m_cl, f'cluster titular ({b.titular1.nunique()} titulares)')

print('=' * 100)
print('2. Regressao logistica (estendida ao exterior): separacao')
tab = pd.crosstab(b.ano_prioridade, b.estendida)
sep = tab[(tab[0] == 0) | (tab[1] == 0)]
print('anos com desfecho constante (quase-separacao):', sep.to_dict('index'))
f_lg = 'estendida' + RHS.format(ano='ano')
lg_bfgs = smf.logit(f_lg, b).fit(disp=0, method='bfgs', maxiter=2000, cov_type='HC1')
coefs = lg_bfgs.params.filter(like='C(ano)')
print('maiores coeficientes de ano (BFGS):', coefs.abs().sort_values().tail(3).round(2).to_dict())
f_lg2 = 'estendida' + RHS.format(ano='ano_g')
lg_newton = smf.logit(f_lg2, b).fit(disp=0, method='newton', maxiter=100, cov_type='HC1')
print('Newton com anos <=2000 agrupados: convergiu =', lg_newton.mle_retvals['converged'])
for lab, m in [('BFGS original', lg_bfgs), ('Newton, anos agrupados', lg_newton)]:
    print('   ', end='')
    linha(m, lab)

print('=' * 100)
print('3. Binomial negativa truncada em zero (n_escritorios >= 1)')
y, X = patsy.dmatrices(f_nb, b, return_type='dataframe')
print('minimo de escritorios:', int(y.values.min()))
tr = TruncatedLFNegativeBinomialP(y, X, truncation=0).fit(disp=0, maxiter=500, method='bfgs')
tr = TruncatedLFNegativeBinomialP(y, X, truncation=0).fit(start_params=tr.params, disp=0, maxiter=100,
                                                         method='newton', cov_type='HC1')
linha(tr, 'truncada em zero')

print('=' * 100)
print('4. Sem as famílias com prioridade anterior a 2001')
s = b[b.ano_prioridade >= 2001].copy()
print('familias excluidas:', len(b) - len(s))
for v in ['n_cit_npl', 'palavras_reiv1', 'n_reivindicacoes']:
    r_all = stats.spearmanr(b.n_escritorios, b[v])[0]
    r_s = stats.spearmanr(s.n_escritorios, s[v])[0]
    print(f'   Spearman tamanho x {v}: todas {r_all:.3f} | sem pre-2001 {r_s:.3f}')
linha(smf.negativebinomial(f_nb, s).fit(disp=0, maxiter=300, cov_type='HC1'), '   NB sem pre-2001')
linha(smf.logit(f_lg, s).fit(disp=0, method='newton', maxiter=100, cov_type='HC1'), '   Logit (Newton) sem pre-2001')

print('=' * 100)
print('5. Validacao ampliada: bootstrap por titular (conjuntos do mesmo titular reamostrados juntos)')
M = pd.read_csv(PARES)


def stats_ob(M):
    m = ConditionalLogit(M.case, np.log2(M[['n_esc']]), groups=M.set).fit(disp=0)
    c, k = M[M.case == 1], M[M.case == 0]
    pairs = k.merge(c[['set', 'n_esc']], on='set', suffixes=('', '_c'))
    auc = (pairs.n_esc_c > pairs.n_esc).mean() + 0.5 * (pairs.n_esc_c == pairs.n_esc).mean()
    return np.exp(m.params.iloc[0]), auc, (c.ip5 >= 3).mean(), (k.ip5 < 3).mean()


est = stats_ob(M)
tit = M[M.case == 1][['set', 'tit']].drop_duplicates()
sets_por_tit = tit.groupby('tit').set.apply(list)
rng = np.random.default_rng(SEMENTE)
reps = []
for i in range(500):
    escolha = rng.choice(sets_por_tit.index, size=len(sets_por_tit), replace=True)
    partes = []
    for j, t in enumerate(escolha):
        sub = M[M.set.isin(sets_por_tit[t])].copy()
        sub['set'] = sub['set'].astype(str) + f'_{j}'
        partes.append(sub)
    reps.append(stats_ob(pd.concat(partes)))
reps = np.array(reps)
nomes = ['RC por duplicacao', 'AUC pareada', 'sensibilidade IP5>=3', 'especificidade IP5>=3']
for k, nm in enumerate(nomes):
    lo, hi = np.percentile(reps[:, k], [2.5, 97.5])
    print(f'   {nm}: {est[k]:.3f} (IC bootstrap por titular {lo:.3f}-{hi:.3f})')
print(f'   titulares: {len(sets_por_tit)}; replicacoes: {len(reps)}; semente {SEMENTE}')
