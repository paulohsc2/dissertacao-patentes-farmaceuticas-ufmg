M = """composicao composicao processo composicao uso_medico composicao biologico composicao composicao metodo_outro
uso_medico diagnostico composicao biologico biologico uso_medico uso_medico biologico composicao biologico
composicao biologico composicao uso_medico composicao uso_medico composicao processo composicao metodo_outro
biologico processo composto processo composto composicao biologico composicao composicao composicao
diagnostico uso_medico diagnostico metodo_outro uso_medico metodo_outro uso_medico composicao biologico composicao
biologico biologico metodo_outro processo uso_medico dispositivo_material composto uso_medico composto biologico
dispositivo_material composicao uso_medico composicao biologico dispositivo_material processo dispositivo_material uso_medico uso_medico
dispositivo_material composicao processo metodo_outro biologico uso_medico metodo_outro composicao uso_medico dispositivo_material
diagnostico composicao metodo_outro diagnostico processo diagnostico composicao biologico composicao processo
biologico forma_solida_sal metodo_outro composto biologico composto uso_medico dispositivo_material dispositivo_material composicao""".split()
import pandas as pd
s = pd.read_csv('amostra_validacao_tipo.csv', dtype={'family_id': str})
assert len(M) == 100
s['tipo_manual'] = M
s.to_csv('amostra_validacao_tipo.csv', index=False)
acc = (s.tipo_reiv1 == s.tipo_manual).mean()
print('acerto', acc, (s.tipo_reiv1 == s.tipo_manual).sum())
cm = pd.crosstab(s.tipo_manual, s.tipo_reiv1, margins=True)
print(cm.to_string())
print(s[s.tipo_reiv1 != s.tipo_manual].to_string())
rec = s.groupby('tipo_manual').apply(lambda g: (g.tipo_reiv1 == g.name).mean()).round(2)
pre = s.groupby('tipo_reiv1').apply(lambda g: (g.tipo_manual == g.name).mean()).round(2)
print('sensibilidade por tipo\n', rec.to_string()); print('precisao por tipo\n', pre.to_string())
from sklearn.metrics import cohen_kappa_score
print('kappa', round(cohen_kappa_score(s.tipo_manual, s.tipo_reiv1), 3))
