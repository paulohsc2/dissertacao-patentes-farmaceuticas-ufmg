# Análise da correlação entre parâmetros de avaliação de patentes farmacêuticas

Material de reprodução da dissertação de mestrado de **Paulo Henrique Sinisterra Cortes**, Programa de Pós-Graduação em Inovação Tecnológica (PPGIT) da Universidade Federal de Minas Gerais (UFMG), 2026. Orientador: Prof. Dr. Marcelo Gomes Speziali.

O repositório reúne as consultas, os roteiros e os dados derivados usados em três partes empíricas do trabalho:

1. **Análise de correlação em larga escala** (Seções 3.9 e 5.6): tamanho da família de patentes, parâmetros de redação das reivindicações e citações à literatura não patentária, em 7.900 famílias farmacêuticas e biotecnológicas sorteadas de uma população de 344.099.
2. **Validação ampliada com o Orange Book** (Seções 3.4 e 5.4): 823 famílias com patente listada no Orange Book e 1.856 controles do mesmo titular.
3. **Verificações de robustez** (Seção 5.6.4): erros-padrão agrupados por titular, binomial negativa truncada em zero, exclusão das famílias com prioridade anterior a 2001, separação no modelo logístico, bootstrap por titular e matriz de confusão da classificação do tipo de reivindicação.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `coleta/` | Roteiro de coleta no BigQuery (`coleta_familias_patentes.py`), separador e classificador de reivindicações (`parser_v4.py`), parâmetros da coleta (semente 2026), distribuição da população, dados por família (`dados_familias.csv.gz`), texto das reivindicações usadas (`reivindicacoes_texto_parte1.csv.gz` a `parte4`) e amostra para conferência do separador |
| `analise/` | Roteiro de análise (`analise.py`), base analítica com as 7.900 famílias (`base_analise.csv.gz`) e saídas: medianas, correlações de Spearman, tipos de reivindicação e regressões |
| `validacao_orangebook/` | Consulta SQL (`main.sql`), roteiros de coorte, pareamento e resumo, dados da coorte e dos pares e resultados |
| `robustez/` | Verificações de robustez (`robustez_banca.py` e saída), amostra de 100 reivindicações classificadas por leitura e matriz de confusão (`matriz_confusao.py` e saída) |

Os arquivos maiores estão compactados em gzip e podem ser lidos diretamente pelo pandas. Os arquivos CSV usam ponto e vírgula como separador e vírgula decimal, exceto os da validação com o Orange Book, que usam vírgula e ponto.

## Como reproduzir

Requisitos: Python 3.10 ou superior, `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn` e, para a coleta, `google-cloud-bigquery` e `db-dtypes`.

```bash
pip install pandas numpy scipy statsmodels scikit-learn google-cloud-bigquery db-dtypes
```

**Coleta** (opcional, consome cota do BigQuery; os dados já estão em `coleta/`):

```bash
cd coleta
python coleta_familias_patentes.py --projeto SEU-PROJETO-GCP --apenas-estimar   # estima o volume, sem custo
python coleta_familias_patentes.py --projeto SEU-PROJETO-GCP
```

**Análise de correlação**:

```bash
cd analise
python analise.py ../coleta/dados_familias.csv.gz
```

**Validação com o Orange Book** (a consulta `main.sql` gera `ob_coorte.csv.gz`; os roteiros rodam na ordem numérica):

```bash
cd validacao_orangebook
python pareamento_an2.py
python resumo_an3.py
```

Os roteiros `reanalise_regressoes.py` e `robustez_regressoes.py` leem `saida_analise/base_analise.csv`; para rodá-los, copie `analise/base_analise.csv.gz` para esse caminho.

**Robustez e matriz de confusão**:

```bash
cd robustez
python robustez_banca.py > robustez_banca.txt
python matriz_confusao.py > matriz_confusao.txt
```

## Fontes e licenças dos dados

- Google Patents Public Data, mantido pelo Google no BigQuery (`patents-public-data.patents.publications`), licença CC BY 4.0.
- ChEMBL, mantido pelo Instituto Europeu de Bioinformática (EMBL-EBI), tabelas de produtos e patentes que reproduzem o Orange Book da FDA (`patents-public-data.ebi_chembl`), licença CC BY-SA 3.0.

Os dados derivados deste repositório herdam as condições dessas fontes.

## Observações

- A classificação do tipo da primeira reivindicação é feita por regras de palavras-chave. Em duas verificações, concordou com a leitura das reivindicações em 90% (60 casos) e 77% (100 casos; κ de Cohen de 0,73). Os erros concentram-se nas categorias residuais.
- A segunda verificação (pasta `robustez/`) foi feita com apoio de ferramenta de inteligência artificial, conforme a declaração de uso de IA da dissertação.
- O tamanho da família é a contagem de escritórios distintos da família simples DOCDB, exceto o código WO, com o EPO contado como um escritório, tal como registrada na data da coleta.

## Como citar

CORTES, Paulo Henrique Sinisterra. **Análise da correlação entre parâmetros de avaliação de patentes farmacêuticas: cobertura de mercado, redação e qualidade, com aplicação às patentes da UFMG**. 2026. Dissertação (Mestrado em Inovação Tecnológica) – Universidade Federal de Minas Gerais, Belo Horizonte, 2026.
