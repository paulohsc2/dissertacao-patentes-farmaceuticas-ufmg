#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coleta_familias_patentes.py  (versão 2: busca ampla)
====================================================

Coleta de dados para testar se a REDAÇÃO de patentes farmacêuticas e
biotecnológicas (nº e comprimento das reivindicações, tipo da 1ª
reivindicação, tamanho do relatório etc.) se relaciona com o TAMANHO DA
FAMÍLIA de patentes.

Fonte: Google Patents Public Data no BigQuery
       (`patents-public-data.patents.publications`).

POPULAÇÃO (padrão)
  * Famílias com pelo menos um pedido publicado (tipo "A", como depositado)
    no WO (PCT), no EP ou nos EUA. Não exige PCT: exigir PCT cortaria
    justamente as famílias pequenas, que só ficaram no país de origem.
    WO/EP/US são os escritórios onde existe texto em inglês "como depositado",
    necessário para comparar a redação.
  * Prioridade de 2001 a 2016 (antes de 2001 os EUA não publicavam pedidos;
    depois de 2016 as famílias ainda estão se formando).
  * CPC dos campos "Pharmaceuticals" e "Biotechnology" da concordância
    IPC-Tecnologia da WIPO (Schmoch, 2008; WIPO, 2008): A61K (exceto A61K8,
    cosméticos), C07G, C07K, C12M, C12N, C12P, C12Q, C12R e C12S. A61P não faz
    parte da concordância e foi retirado. Para só fármacos use --campo farmaceutico.
  * Sorteio aleatório reprodutível (semente fixa) de 10.000 famílias, feito
    dentro do BigQuery. A distribuição de tamanho de família de TODA a
    população é salva à parte, para você comparar com a amostra.

GRUPOS OPCIONAIS (desligados por padrão)
  referencia : famílias listadas em "referencias.csv" (p.ex. Orange Book).
  titular    : famílias de um titular, via --titular "REGEX"
               (p.ex. --titular "UNIV.*MINAS GERAIS" para a UFMG depois).

COMO RODAR (opção mais simples: Google Colab)
  1. Crie um projeto gratuito no Google Cloud (o "sandbox" do BigQuery dá
     1 TB de consulta por mês sem cartão de crédito).
  2. No Colab:
        !pip install google-cloud-bigquery db-dtypes pandas
        %run coleta_familias_patentes.py --projeto SEU-PROJETO --apenas-estimar
     Isso NÃO cobra nada; só mostra quantos GB cada consulta vai processar
     (e já confere a sintaxe das consultas).
  3. Se a estimativa couber na cota, rode de novo sem --apenas-estimar.
     Se a consulta B (reivindicações + relatório) passar do limite, use
     --sem-descricao (o relatório descritivo é a coluna mais pesada).
  Outras opções: --amostra 20000   --anos 2005 2015   --campo farmaceutico
  Fora do Colab, autentique antes com:  gcloud auth application-default login

  Teste do separador de reivindicações (não usa a internet):
        python coleta_familias_patentes.py --testar-parser

SAÍDAS (pasta saida_coleta/; CSV com ';' e vírgula decimal, abre direto no Excel)
  dados_familias.csv           1 linha por família × grupo, com todas as variáveis
  distribuicao_populacao.csv   nº de famílias por tamanho, população vs. amostra
  reivindicacoes_texto.csv     texto integral das reivindicações usadas (auditoria)
  validacao_parser.csv         40 casos sorteados para você conferir à mão
  parametros_coleta.json       parâmetros e data da coleta (para a metodologia)
  cache/                       resultados das consultas (rodar de novo não cobra)

DECISÕES METODOLÓGICAS (descrever na dissertação)
  * Família = família simples DOCDB (campo family_id do Google Patents).
    n_escritorios conta escritórios distintos exceto o WO; o EP conta como 1
    (não é expandido nos estados validados). n_escritorios = 0 significa
    família só com o pedido WO, sem nenhuma fase nacional.
  * O texto analisado é o da publicação COMO DEPOSITADA, em inglês, nesta
    ordem de preferência: WO A1/A2 > EP A1/A2 > US A1. Assim a redação é
    medida antes da decisão de estender a família e antes das emendas do
    exame. A coluna fonte_reivindicacoes diz de onde veio o texto (use-a como
    controle nas regressões).
  * Reivindicação dependente = a que remete a outra ("claim 1", "any one of
    the preceding claims"...). Uma reivindicação de categoria diferente que
    remete a outra (p.ex. "A composition comprising the compound of claim 1")
    também conta como dependente aqui.
  * O tipo da 1ª reivindicação é classificado por regras de palavras-chave
    (inspirado em Kapczynski, Park & Sampat, 2012). Confira validacao_parser.csv.
  * Citações feitas (n_cit_patentes, n_cit_npl) vêm da publicação-âncora
    (WO > EP > US), e não da soma da família, para não inflar o indicador com
    o tamanho da família. pais_ancora diz qual relatório de busca foi usado.
  * Citações recebidas: famílias citantes distintas, sem a própria família,
    em até 5 anos após a prioridade.
  * carteira_titular = nº de famílias do maior titular da família dentro da
    população (proxy do porte do titular).
"""

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO — ajuste aqui ou pela linha de comando
# ---------------------------------------------------------------------------
CAMPOS_CPC = {
    # Sintaxe RE2 do BigQuery (sem lookahead); a exclusão é aplicada à parte.
    "farmaceutico": r"^A61K",
    "farmaceutico_biotecnologia": r"^(A61K|C07G|C07K|C12M|C12N|C12P|C12Q|C12R|C12S)",
}

CONFIG = {
    "projeto_gcp": os.environ.get("GCP_PROJETO", "SEU-PROJETO-GCP"),
    "prioridade_inicio": 20010101,
    "prioridade_fim": 20161231,
    "campo": "farmaceutico_biotecnologia",
    "cpc_excluir": r"^A61K8/",                  # cosméticos
    "escritorios_populacao": ["WO", "EP", "US"],
    "amostra_n": 10000,
    "semente": 2026,
    "titular_regex": None,                      # opcional (--titular)
    "arquivo_referencias": "referencias.csv",   # opcional
    "incluir_descricao": True,                  # nº de palavras, exemplos e figuras
    "incluir_citacoes_futuras": True,
    "janela_citacoes_anos": 5,
    "limite_gb_por_consulta": 900,              # trava de segurança
    "limite_gb_total": 950,                     # cota gratuita mensal = 1.000 GB
    "pasta_saida": "saida_coleta_v2",
}

TABELA_PUB = "`patents-public-data.patents.publications`"


# ---------------------------------------------------------------------------
# CONSULTAS SQL
# ---------------------------------------------------------------------------
EXTRA_REFERENCIA = r"""
  SELECT DISTINCT p.family_id, 'referencia' AS grupo
  FROM TABELA_PUB AS p
  WHERE p.family_id != '-1'
    AND REGEXP_EXTRACT(p.publication_number, r'^[A-Z]{2}-[^-]+-') IN UNNEST(@ref_prefixos)"""

EXTRA_TITULAR = r"""
  SELECT DISTINCT p.family_id, 'titular' AS grupo
  FROM TABELA_PUB AS p
  WHERE p.family_id != '-1'
    AND EXISTS (SELECT 1 FROM UNNEST(p.assignee_harmonized) AS a
                WHERE REGEXP_CONTAINS(a.name, @titular_regex))"""

EXTRA_VAZIO = r"""
  SELECT CAST(NULL AS STRING) AS family_id, CAST(NULL AS STRING) AS grupo
  FROM UNNEST([1]) WHERE FALSE"""

# Consulta A: define a população, calcula as métricas de família e da
# publicação-âncora, a carteira do titular, e sorteia a amostra.
SQL_A = r"""
WITH alvo_pop AS (
  SELECT DISTINCT p.family_id
  FROM TABELA_PUB AS p
  WHERE p.country_code IN UNNEST(@escritorios_pop)
    AND STARTS_WITH(p.kind_code, 'A')
    AND p.priority_date BETWEEN @prio_ini AND @prio_fim
    AND p.family_id != '-1'
    AND EXISTS (SELECT 1 FROM UNNEST(p.cpc) AS c
                WHERE REGEXP_CONTAINS(c.code, @cpc_incluir)
                  AND NOT REGEXP_CONTAINS(c.code, @cpc_excluir))
),
alvo_extra AS (
/*EXTRAS*/
),
alvo_todos AS (
  SELECT family_id FROM alvo_pop
  UNION DISTINCT
  SELECT family_id FROM alvo_extra
),
pubs AS (
  SELECT p.family_id, p.publication_number, p.country_code, p.kind_code,
         p.priority_date, p.publication_date, p.grant_date,
         p.inventor_harmonized, p.assignee_harmonized, p.cpc, p.citation
  FROM TABELA_PUB AS p
  WHERE p.family_id IN (SELECT family_id FROM alvo_todos)
),
fam AS (
  SELECT
    family_id,
    COUNT(DISTINCT IF(country_code != 'WO', country_code, NULL)) AS n_escritorios,
    COUNT(DISTINCT IF(country_code != 'WO' AND grant_date > 0, country_code, NULL))
      AS n_escritorios_concedidos,
    COUNT(DISTINCT publication_number) AS n_publicacoes,
    MIN(IF(priority_date > 0, priority_date, NULL)) AS prioridade,
    STRING_AGG(DISTINCT country_code, ' ' ORDER BY country_code) AS escritorios,
    LOGICAL_OR(country_code = 'WO') AS tem_wo,
    LOGICAL_OR(country_code = 'US') AS tem_us,
    LOGICAL_OR(country_code = 'EP') AS tem_ep,
    LOGICAL_OR(country_code = 'JP') AS tem_jp,
    LOGICAL_OR(country_code = 'CN') AS tem_cn,
    LOGICAL_OR(country_code = 'BR') AS tem_br,
    LOGICAL_OR(country_code = 'US' AND grant_date > 0) AS concedida_us,
    LOGICAL_OR(country_code = 'EP' AND grant_date > 0) AS concedida_ep
  FROM pubs
  GROUP BY family_id
),
ancora AS (
  SELECT * EXCEPT (rn) FROM (
    SELECT
      family_id,
      publication_number AS pub_ancora,
      country_code AS pais_ancora,
      ARRAY_LENGTH(inventor_harmonized) AS n_inventores,
      ARRAY(SELECT DISTINCT a.name FROM UNNEST(assignee_harmonized) AS a WHERE a.name != '')
        AS titulares_arr,
      ARRAY_TO_STRING(ARRAY(SELECT DISTINCT a.name FROM UNNEST(assignee_harmonized) AS a), '; ')
        AS titulares,
      ARRAY_TO_STRING(ARRAY(SELECT DISTINCT a.country_code FROM UNNEST(assignee_harmonized) AS a), ' ')
        AS paises_titulares,
      (SELECT COUNT(DISTINCT SUBSTR(c.code, 1, 4)) FROM UNNEST(cpc) AS c) AS n_cpc_subclasses,
      (SELECT COUNT(DISTINCT c.code) FROM UNNEST(cpc) AS c) AS n_cpc_grupos,
      (SELECT c.code FROM UNNEST(cpc) AS c WHERE c.first LIMIT 1) AS cpc_principal,
      (SELECT COUNT(*) FROM UNNEST(citation) AS x WHERE x.publication_number != '') AS n_cit_patentes,
      (SELECT COUNT(*) FROM UNNEST(citation) AS x WHERE x.npl_text != '') AS n_cit_npl,
      ROW_NUMBER() OVER (
        PARTITION BY family_id
        ORDER BY
          CASE
            WHEN country_code = 'WO' AND STARTS_WITH(kind_code, 'A') THEN 0
            WHEN country_code = 'EP' AND STARTS_WITH(kind_code, 'A') THEN 1
            WHEN country_code = 'US' AND STARTS_WITH(kind_code, 'A') THEN 2
            ELSE 3
          END,
          publication_date
      ) AS rn
    FROM pubs
  )
  WHERE rn = 1
),
base AS (
  SELECT f.*, an.* EXCEPT (family_id)
  FROM fam AS f
  JOIN ancora AS an USING (family_id)
),
carteira AS (
  SELECT b.family_id, MAX(t.n) AS carteira_titular
  FROM base AS b
  CROSS JOIN UNNEST(b.titulares_arr) AS nome
  JOIN (
    SELECT nome2, COUNT(DISTINCT b2.family_id) AS n
    FROM base AS b2
    JOIN alvo_pop AS ap ON ap.family_id = b2.family_id
    CROSS JOIN UNNEST(b2.titulares_arr) AS nome2
    GROUP BY nome2
  ) AS t ON t.nome2 = nome
  GROUP BY b.family_id
),
pop_base AS (
  SELECT b.*, COUNT(*) OVER () AS n_populacao
  FROM base AS b
  JOIN alvo_pop AS ap ON ap.family_id = b.family_id
),
amostra AS (
  SELECT 'amostra' AS grupo, pb.*
  FROM pop_base AS pb
  ORDER BY FARM_FINGERPRINT(CONCAT(pb.family_id, '-', CAST(@semente AS STRING)))
  LIMIT /*AMOSTRA_N*/
),
extras AS (
  SELECT e.grupo, b.*, CAST(NULL AS INT64) AS n_populacao
  FROM alvo_extra AS e
  JOIN base AS b ON b.family_id = e.family_id
),
distribuicao AS (
  SELECT TO_JSON_STRING(ARRAY_AGG(STRUCT(n_escritorios, n) ORDER BY n_escritorios))
           AS distribuicao_populacao
  FROM (SELECT n_escritorios, COUNT(*) AS n FROM pop_base GROUP BY n_escritorios)
)
SELECT
  r.* EXCEPT (titulares_arr),
  COALESCE(c.carteira_titular, 0) AS carteira_titular,
  r.family_id IN (SELECT family_id FROM alvo_pop) AS familia_na_populacao,
  d.distribuicao_populacao
FROM (SELECT * FROM amostra UNION ALL SELECT * FROM extras) AS r
LEFT JOIN carteira AS c ON c.family_id = r.family_id
CROSS JOIN distribuicao AS d
"""

# Consulta B: reivindicações em inglês das publicações "como depositadas".
SQL_B = r"""
SELECT
  p.family_id,
  p.publication_number,
  p.country_code,
  p.kind_code,
  p.publication_date,
  cl.text AS reivindicacoes_texto,
  cl.truncated AS reivindicacoes_truncadas
  /*DESCRICAO*/
FROM TABELA_PUB AS p
CROSS JOIN UNNEST(p.claims_localized) AS cl
WHERE p.family_id IN UNNEST(@familias)
  AND cl.language = 'en'
  AND (
        (p.country_code IN ('WO', 'EP') AND p.kind_code IN ('A1', 'A2'))
     OR (p.country_code = 'US' AND p.kind_code = 'A1')
  )
"""

SQL_B_DESCRICAO = r""",
  (SELECT ARRAY_LENGTH(REGEXP_EXTRACT_ALL(d.text, r'\S+'))
     FROM UNNEST(p.description_localized) AS d
     WHERE d.language = 'en' LIMIT 1) AS descricao_palavras,
  (SELECT MAX(SAFE_CAST(n AS INT64))
     FROM UNNEST(p.description_localized) AS d,
          UNNEST(REGEXP_EXTRACT_ALL(d.text, r'(?i)\bexample\s+(\d{1,4})\b')) AS n
     WHERE d.language = 'en') AS descricao_n_exemplos,
  (SELECT MAX(SAFE_CAST(n AS INT64))
     FROM UNNEST(p.description_localized) AS d,
          UNNEST(REGEXP_EXTRACT_ALL(d.text, r'(?i)\bfig(?:ure)?s?\.?\s*(\d{1,3})\b')) AS n
     WHERE d.language = 'en') AS descricao_n_figuras"""

# Consulta C: citações recebidas, por FAMÍLIA citante, sem autocitação de família.
SQL_C = r"""
WITH membros AS (
  SELECT publication_number, family_id
  FROM TABELA_PUB
  WHERE family_id IN UNNEST(@familias)
)
SELECT m.family_id, p.family_id AS familia_citante, MIN(p.publication_date) AS data_citante
FROM TABELA_PUB AS p
CROSS JOIN UNNEST(p.citation) AS c
JOIN membros AS m ON c.publication_number = m.publication_number
WHERE p.family_id != m.family_id AND p.family_id != '-1'
GROUP BY 1, 2
"""


def _sql(texto):
    return texto.replace("TABELA_PUB", TABELA_PUB)


def montar_sql_familias(cfg, ref_prefixos):
    params = [
        ("escritorios_pop", "STRING", list(cfg["escritorios_populacao"])),
        ("prio_ini", "INT64", int(cfg["prioridade_inicio"])),
        ("prio_fim", "INT64", int(cfg["prioridade_fim"])),
        ("cpc_incluir", "STRING", CAMPOS_CPC[cfg["campo"]]),
        ("cpc_excluir", "STRING", cfg["cpc_excluir"]),
        ("semente", "INT64", int(cfg["semente"])),
    ]
    extras = []
    if ref_prefixos:
        extras.append(EXTRA_REFERENCIA)
        params.append(("ref_prefixos", "STRING", sorted(ref_prefixos)))
    if cfg.get("titular_regex"):
        extras.append(EXTRA_TITULAR)
        params.append(("titular_regex", "STRING", cfg["titular_regex"]))
    sql = (SQL_A.replace("/*EXTRAS*/", "\n  UNION ALL\n".join(extras) if extras else EXTRA_VAZIO)
                .replace("/*AMOSTRA_N*/", str(int(cfg["amostra_n"]))))
    return _sql(sql), params


def montar_sql_reivindicacoes(cfg, familias):
    desc = SQL_B_DESCRICAO if cfg["incluir_descricao"] else ""
    return _sql(SQL_B.replace("/*DESCRICAO*/", desc)), [("familias", "STRING", list(familias))]


def montar_sql_citacoes(familias):
    return _sql(SQL_C), [("familias", "STRING", list(familias))]


# ---------------------------------------------------------------------------
# ACESSO AO BIGQUERY (com estimativa de custo, trava e cache)
# ---------------------------------------------------------------------------
class ConsultorBigQuery:
    def __init__(self, projeto, pasta_cache, limite_consulta_gb, limite_total_gb, apenas_estimar):
        try:
            from google.cloud import bigquery
        except ImportError:
            sys.exit("Instale antes: pip install google-cloud-bigquery db-dtypes pandas")
        try:  # autenticação automática no Google Colab (use %run, não !python)
            from google.colab import auth  # type: ignore
            auth.authenticate_user()
        except Exception:
            pass
        self.bq = bigquery
        self.cliente = bigquery.Client(project=projeto)
        self.pasta_cache = pasta_cache
        self.limite_consulta_gb = limite_consulta_gb
        self.limite_total_gb = limite_total_gb
        self.apenas_estimar = apenas_estimar
        self.total_gb = 0.0
        os.makedirs(pasta_cache, exist_ok=True)

    def _params(self, params):
        out = []
        for nome, tipo, valor in params:
            if isinstance(valor, (list, tuple)):
                out.append(self.bq.ArrayQueryParameter(nome, tipo, list(valor)))
            else:
                out.append(self.bq.ScalarQueryParameter(nome, tipo, valor))
        return out

    def consultar(self, sql, params, rotulo):
        chave = hashlib.sha1((sql + json.dumps(params, sort_keys=True, default=str)).encode()).hexdigest()[:16]
        arq = os.path.join(self.pasta_cache, f"{rotulo}_{chave}.pkl")
        if os.path.exists(arq) and not self.apenas_estimar:
            print(f"[{rotulo}] resultado já está no cache ({arq}); nada será cobrado.")
            return pd.read_pickle(arq)

        teste = self.bq.QueryJobConfig(query_parameters=self._params(params),
                                       dry_run=True, use_query_cache=False)
        gb = self.cliente.query(sql, job_config=teste).total_bytes_processed / 1e9
        print(f"[{rotulo}] estimativa: {gb:,.1f} GB processados")
        if self.apenas_estimar:
            self.total_gb += gb
            return None
        if gb > self.limite_consulta_gb:
            sys.exit(f"[{rotulo}] {gb:,.0f} GB passa do limite por consulta "
                     f"({self.limite_consulta_gb} GB). Tente --sem-descricao.")
        if self.total_gb + gb > self.limite_total_gb:
            sys.exit(f"[{rotulo}] o total da execução passaria de {self.limite_total_gb} GB. "
                     "Rode as etapas em meses diferentes (o cache guarda o que já foi feito) "
                     "ou use --sem-descricao / --sem-citacoes.")

        cfg = self.bq.QueryJobConfig(query_parameters=self._params(params),
                                     maximum_bytes_billed=int((gb * 1.05 + 1) * 1e9))
        print(f"[{rotulo}] executando...")
        df = self.cliente.query(sql, job_config=cfg).to_dataframe(create_bqstorage_client=False)
        self.total_gb += gb
        df.to_pickle(arq)
        print(f"[{rotulo}] {len(df):,} linhas")
        return df


# ---------------------------------------------------------------------------
# ANÁLISE DO TEXTO DAS REIVINDICAÇÕES
# ---------------------------------------------------------------------------
# Início de reivindicação: número seguido de ponto/parêntese e letra maiúscula.
# Só aceitamos a numeração em sequência (1, 2, 3...), o que evita confundir
# números dentro do texto (p.ex. "C1-6 alquila", "pH 7. ") com novas reivindicações.
RE_INICIO = re.compile(r'(?:^|(?<=[\s:]))(\d{1,3})\s{0,2}[.)]\s+(?=["“(\[]?[A-Z])')

RE_DEPENDENTE = re.compile(
    r"\bclaims?\s*(?:no\.?\s*)?\d+"
    r"|\b(?:any|one)\s+(?:one\s+)?of\s+(?:the\s+)?(?:preceding|previous|foregoing|above|prior)\s+claims"
    r"|\b(?:any\s+)?(?:preceding|previous|foregoing)\s+claims?\b",
    re.I,
)

# Ordem importa: a primeira regra que casar define o tipo.
REGRAS_TIPO = [
    ("uso_medico", r"\bfor use (?:in|as)\b|^(?:the )?use of\b|^(?:a |an )?(?:method|process) (?:of|for) "
                   r"(?:the )?(?:treat|prevent|prophyla|ameliorat|inhibit|reduc|alleviat|manag|"
                   r"suppress|delay|improv|enhanc|induc|modulat)|^(?:a |an )?method of therapy"),
    ("processo", r"^(?:a |an )?(?:process|method) (?:of|for) (?:the )?(?:prepar|produc|manufactur|"
                 r"making|synthes|obtain|purif|isolat|formulat)|^(?:a |an )?process\b"),
    ("forma_solida_sal", r"^(?:an? )?(?:substantially pure |isolated )?(?:crystalline|crystal|polymorph|"
                         r"amorphous|solid form|salt|hydrate|solvate|co-?crystal)s?\b"),
    ("composicao", r"^(?:an? )?(?:[a-z\-]+ ){0,3}(?:composition|formulation|dosage form|tablet|capsule|"
                   r"kit|combination|preparation|vaccine|emulsion|suspension|medicament|"
                   r"nanoparticle|liposome)s?\b"),
    ("biologico", r"^(?:an? )?(?:[a-z\-]+ ){0,3}(?:antibody|antibodies|antigen[- ]binding|polypeptide|"
                  r"peptide|protein|nucleic acid|polynucleotide|oligonucleotide|sirna|rna|dna|vector|"
                  r"cell|cells|virus|bacteri\w*|strain|construct)\b"),
    ("composto", r"^(?:an? )?(?:[a-z\-]+ ){0,2}(?:compound|compounds|substance|molecule|derivative)s?\b"
                 r"|\bcompound (?:of|having|represented by|according to) (?:the )?(?:general )?formula\b"),
    ("diagnostico", r"^(?:an? )?(?:method|process|assay) (?:of|for) (?:the )?(?:diagnos|detect|"
                    r"determin|identify|screen|predict|assess|measur|monitor)"),
    ("metodo_outro", r"^(?:an? )?(?:method|process|use)\b"),
]
REGRAS_TIPO = [(nome, re.compile(rx)) for nome, rx in REGRAS_TIPO]
RE_MARKUSH = re.compile(r"\bformulae?\s*\(?\s*[IVX]{1,4}[a-z]?\s*\)?", re.I)


def contar_palavras(s):
    return len(re.findall(r"\S+", s)) if isinstance(s, str) else 0


def separar_reivindicacoes(texto):
    """Devolve (lista de reivindicações, método usado)."""
    if not isinstance(texto, str) or not texto.strip():
        return [], "vazio"
    esperado, inicios = 1, []
    for m in RE_INICIO.finditer(texto):
        if int(m.group(1)) == esperado:
            inicios.append((m.start(), m.end()))
            esperado += 1
    if inicios:
        partes = []
        for i, (_, fim) in enumerate(inicios):
            prox = inicios[i + 1][0] if i + 1 < len(inicios) else len(texto)
            partes.append(" ".join(texto[fim:prox].split()))
        return [p for p in partes if p], "numeracao"
    # Sem numeração: tenta separar por quebras de linha.
    linhas = [" ".join(l.split()) for l in re.split(r"\n+", texto) if len(l.strip()) > 20]
    if len(linhas) >= 2:
        return linhas, "linhas"
    return [" ".join(texto.split())], "texto_unico"


def classificar_tipo(reiv):
    s = reiv.strip().lstrip("\"“'(").lower()
    s = re.sub(r"^(?:what is claimed is|we claim|i claim|claims?)\s*:?\s*", "", s)
    inicio = s[:300]
    for nome, rx in REGRAS_TIPO:
        if rx.search(inicio):
            return nome
    return "outro"


def medir_reivindicacoes(texto):
    partes, metodo = separar_reivindicacoes(texto)
    res = {
        "metodo_parse": metodo, "n_reivindicacoes": np.nan, "n_independentes": np.nan,
        "palavras_reiv1": np.nan, "palavras_menor_indep": np.nan, "palavras_media_indep": np.nan,
        "palavras_total_reiv": np.nan, "tipo_reiv1": None, "reiv1_formula_markush": None,
        "parse_suspeito": True, "reiv1_inicio": None,
    }
    if not partes:
        return res
    dependente = [bool(RE_DEPENDENTE.search(p)) for p in partes]
    dependente[0] = False  # a 1ª reivindicação é sempre independente
    pal = [contar_palavras(p) for p in partes]
    pal_ind = [w for w, d in zip(pal, dependente) if not d]
    res.update(
        n_reivindicacoes=len(partes),
        n_independentes=len(pal_ind),
        palavras_reiv1=pal[0],
        palavras_menor_indep=min(pal_ind),
        palavras_media_indep=round(float(np.mean(pal_ind)), 1),
        palavras_total_reiv=sum(pal),
        tipo_reiv1=classificar_tipo(partes[0]),
        reiv1_formula_markush=bool(RE_MARKUSH.search(partes[0])),
        # Suspeito: não achou numeração, ou achou 1 só reivindicação num texto longo.
        parse_suspeito=(metodo != "numeracao") or (len(partes) == 1 and contar_palavras(texto) > 600),
        reiv1_inicio=partes[0][:400],
    )
    return res


try:  # versão refinada do separador/classificador (v4), se disponível
    from parser_v4 import medir_reivindicacoes, separar_reivindicacoes, classificar_tipo  # noqa: F401,F811
except ImportError:
    pass

# ---------------------------------------------------------------------------
# PREPARAÇÃO DOS DADOS
# ---------------------------------------------------------------------------
RE_ACADEMICO = re.compile(
    r"\bUNIV|UNIVERSI|\bINST\b|INSTITUT|FUNDA[CÇ][AÃ]O|FOUNDATION|\bCOLLEGE\b|HOSPITAL|\bCNRS\b|"
    r"\bINSERM\b|\bCSIC\b|FIOCRUZ|EMBRAPA|FRAUNHOFER|MAX PLANCK|\bACAD|"
    r"\bRES(?:EARCH)?\s+(?:COUNCIL|CENT|FOUND)|COMMISSARIAT|HEALTH AND HUMAN SERVICES|"
    r"\bCENT(?:RE|ER|RO)\b|\bCONSEJO\b|\bCNPQ\b|\bFAPE",
    re.I,
)


def tipo_titular(titulares):
    nomes = [n.strip() for n in str(titulares or "").split(";") if n.strip()]
    if not nomes:
        return "sem_titular"
    acad = [bool(RE_ACADEMICO.search(n)) for n in nomes]
    if all(acad):
        return "academico"
    if any(acad):
        return "misto"
    return "nao_academico"


def normalizar_referencia(x):
    s = str(x).strip().upper().replace(" ", "").replace(",", "")
    if re.match(r"^(RE)?\d+$", s):              # só o número: assume patente dos EUA
        return f"US-{s}-"
    m = re.match(r"^([A-Z]{2})-?([A-Z]{0,2}\d+)(?:-?[A-Z]\d?)?$", s)
    return f"{m.group(1)}-{m.group(2)}-" if m else None


def ler_referencias(caminho):
    if not caminho or not os.path.exists(caminho):
        return []
    df = pd.read_csv(caminho, sep=None, engine="python", dtype=str)
    col = "publication_number" if "publication_number" in df.columns else df.columns[0]
    prefixos = {normalizar_referencia(v) for v in df[col].dropna()}
    prefixos.discard(None)
    print(f"Referências: {len(prefixos)} números válidos lidos de {caminho}")
    return sorted(prefixos)


FAIXAS_BINS = [-1, 0, 1, 4, 9, np.inf]
FAIXAS_ROTULOS = ["0 (so WO)", "1", "2-4", "5-9", "10+"]


def preparar_familias(df):
    df = df.copy()
    for c in ["n_escritorios", "n_escritorios_concedidos", "n_publicacoes", "prioridade",
              "n_inventores", "n_cpc_subclasses", "n_cpc_grupos", "n_cit_patentes", "n_cit_npl",
              "carteira_titular", "n_populacao"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["ano_prioridade"] = (df["prioridade"] // 10000).astype("Int64")
    df["estendida_exterior"] = df["n_escritorios"] >= 2
    df["faixa_familia"] = pd.cut(df["n_escritorios"].astype(float), bins=FAIXAS_BINS,
                                 labels=FAIXAS_ROTULOS)
    df["tipo_titular"] = df["titulares"].map(tipo_titular)
    return df


def distribuicao_populacao(df_a):
    """Compara a distribuição de n_escritorios da população com a da amostra."""
    if "distribuicao_populacao" not in df_a or df_a.empty:
        return pd.DataFrame()
    pop = pd.DataFrame(json.loads(df_a["distribuicao_populacao"].dropna().iloc[0]))
    pop = pop.rename(columns={"n": "familias_populacao"})
    amo = (df_a[df_a["grupo"] == "amostra"]["n_escritorios"].astype(int)
           .value_counts().rename("familias_amostra").reset_index())
    out = pop.merge(amo, on="n_escritorios", how="left").fillna({"familias_amostra": 0})
    out["familias_amostra"] = out["familias_amostra"].astype(int)
    out["pct_populacao"] = (100 * out["familias_populacao"] / out["familias_populacao"].sum()).round(2)
    out["pct_amostra"] = (100 * out["familias_amostra"] / max(out["familias_amostra"].sum(), 1)).round(2)
    return out.sort_values("n_escritorios")


def escolher_texto(df_b):
    """Uma publicação por família: WO > EP > US, a mais antiga."""
    if df_b is None or df_b.empty:
        return pd.DataFrame(columns=["family_id"])
    ordem = {"WO": 0, "EP": 1, "US": 2}
    b = df_b.copy()
    b["_ordem"] = b["country_code"].map(ordem)
    b = b.sort_values(["family_id", "_ordem", "publication_date"]).drop_duplicates("family_id")
    return b.drop(columns="_ordem").rename(columns={
        "publication_number": "pub_reivindicacoes",
        "country_code": "fonte_reivindicacoes",
        "kind_code": "tipo_doc_reivindicacoes",
        "publication_date": "data_pub_reivindicacoes",
    })


def contar_citacoes(df_c, familias_prioridade, janela_anos):
    col_janela = f"cit_futuras_{janela_anos}a"
    if df_c is None or df_c.empty:
        return pd.DataFrame(columns=["family_id", "cit_futuras_total", col_janela])
    c = df_c.merge(familias_prioridade, on="family_id", how="left")
    c["data_citante"] = pd.to_numeric(c["data_citante"], errors="coerce")
    limite = pd.to_numeric(c["prioridade"], errors="coerce") + janela_anos * 10000  # AAAAMMDD
    c["na_janela"] = (c["data_citante"] > 0) & (c["data_citante"] <= limite)
    out = c.groupby("family_id").agg(
        cit_futuras_total=("familia_citante", "nunique"),
        cit_na_janela=("na_janela", "sum"),
    ).reset_index()
    return out.rename(columns={"cit_na_janela": col_janela})


def processar(df_a, df_b, df_c, cfg):
    """Junta as três consultas e calcula as métricas de redação."""
    familias = preparar_familias(df_a).drop(columns=["distribuicao_populacao"], errors="ignore")
    textos = escolher_texto(df_b)
    if len(textos):
        met = pd.DataFrame([medir_reivindicacoes(t) for t in textos["reivindicacoes_texto"]],
                           index=textos.index)
        textos = pd.concat([textos, met], axis=1)
    dados = familias.merge(textos.drop(columns=["reivindicacoes_texto"], errors="ignore"),
                           on="family_id", how="left")
    dados["tem_texto_ingles"] = (dados["pub_reivindicacoes"].notna()
                                 if "pub_reivindicacoes" in dados else False)

    if df_c is not None:
        prio = familias.drop_duplicates("family_id")[["family_id", "prioridade"]]
        cit = contar_citacoes(df_c, prio, int(cfg["janela_citacoes_anos"]))
        dados = dados.merge(cit, on="family_id", how="left")
        for col in cit.columns:
            if col != "family_id":
                dados[col] = dados[col].fillna(0).astype(int)
    return dados, textos


# ---------------------------------------------------------------------------
# SAÍDAS
# ---------------------------------------------------------------------------
def salvar_csv(df, caminho):
    df.to_csv(caminho, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    print(f"  -> {caminho} ({len(df):,} linhas)")


def resumo(dados):
    print("\n================ RESUMO RÁPIDO ================")
    print(dados.groupby("grupo").agg(
        familias=("family_id", "nunique"),
        com_texto_ingles=("tem_texto_ingles", "sum"),
        mediana_escritorios=("n_escritorios", "median"),
    ).to_string())
    if "n_populacao" in dados and dados["n_populacao"].notna().any():
        print(f"\nTamanho da população: {int(dados['n_populacao'].dropna().iloc[0]):,} famílias")
    ok = (dados["grupo"] == "amostra") & dados["tem_texto_ingles"] & \
        ~dados["parse_suspeito"].fillna(True).astype(bool)
    am = dados[ok]
    if am.empty:
        return
    print("\nAmostra — medianas por faixa de família (nº de escritórios):")
    cols = ["n_reivindicacoes", "n_independentes", "palavras_reiv1", "palavras_menor_indep", "n_cit_npl"]
    if "descricao_palavras" in am:
        cols.append("descricao_palavras")
    print(am.groupby("faixa_familia", observed=True)[cols].median().to_string())
    print("\nCorrelação de Spearman com n_escritorios (só descritiva; use as regressões para concluir):")
    corr = am[["n_escritorios"] + cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    print(corr["n_escritorios"].drop("n_escritorios").round(3).to_string())
    print("\nTipo da 1ª reivindicação (contagem):")
    print(am["tipo_reiv1"].value_counts().to_string())
    print("\nOrigem do texto das reivindicações:")
    print(am["fonte_reivindicacoes"].value_counts().to_string())
    com_texto = dados[dados["tem_texto_ingles"]]
    taxa = com_texto["parse_suspeito"].astype(bool).mean() if len(com_texto) else float("nan")
    print(f"\nTaxa de parse suspeito (famílias com texto): {taxa:.1%} — confira validacao_parser.csv")


# ---------------------------------------------------------------------------
# TESTE DO SEPARADOR (sem internet)
# ---------------------------------------------------------------------------
def testar_parser():
    casos = [
        ("1. A compound of formula (I) wherein R1 is C1-6 alkyl, or a pharmaceutically "
         "acceptable salt thereof. 2. The compound of claim 1, wherein R1 is methyl. "
         "3. A pharmaceutical composition comprising the compound according to claim 1. "
         "4. A method of treating cancer comprising administering a compound of formula (I).",
         dict(n=4, ind=2, tipo="composto", markush=True)),
        ("What is claimed is: 1. A method of treating diabetes in a subject, comprising "
         "administering 5 mg. 2. The method of claim 1, wherein the subject is human.",
         dict(n=2, ind=1, tipo="uso_medico", markush=False)),
        ("1. A crystalline form of compound X characterized by peaks at 7. 2 and 9. 4 degrees. "
         "2. The crystalline form according to any one of the preceding claims.",
         dict(n=2, ind=1, tipo="forma_solida_sal", markush=False)),
        ("1. An isolated monoclonal antibody that binds PD-1. 2. The antibody of claim 1 "
         "which is humanized. 3. A process for preparing the antibody of claim 1.",
         dict(n=3, ind=1, tipo="biologico", markush=False)),
        ("1. A pharmaceutical composition comprising ibuprofen and a carrier. "
         "2. Use of the composition of claim 1 for treating pain.",
         dict(n=2, ind=1, tipo="composicao", markush=False)),
        ("1. A compound for use in the treatment of malaria. 2. The compound for use "
         "according to claim 1.", dict(n=2, ind=1, tipo="uso_medico", markush=False)),
        ("1. A process for preparing a compound of formula (II), comprising reacting A with B.",
         dict(n=1, ind=1, tipo="processo", markush=True)),
    ]
    ok = True
    for texto, esp in casos:
        r = medir_reivindicacoes(texto)
        obtido = dict(n=r["n_reivindicacoes"], ind=r["n_independentes"],
                      tipo=r["tipo_reiv1"], markush=r["reiv1_formula_markush"])
        ok &= obtido == esp
        print(f"[{'OK ' if obtido == esp else 'ERRO'}] {obtido}  <- {texto[:60]}...")
    for x, esp in [("7041677", "US-7041677-"), ("US7041677B2", "US-7041677-"),
                   ("US-7041677-B2", "US-7041677-"), ("RE45678", "US-RE45678-"),
                   ("EP 1234567 B1", "EP-1234567-")]:
        got = normalizar_referencia(x)
        ok &= got == esp
        print(f"[{'OK ' if got == esp else 'ERRO'}] {x} -> {got}")
    for nome, esp in [("PFIZER", "nao_academico"), ("UNIV CALIFORNIA", "academico"),
                      ("NOVARTIS AG; UNIV BASEL", "misto"), ("", "sem_titular")]:
        got = tipo_titular(nome)
        ok &= got == esp
        print(f"[{'OK ' if got == esp else 'ERRO'}] titular '{nome}' -> {got}")
    print("\nTudo certo." if ok else "\nHá erros acima.")
    return ok


# ---------------------------------------------------------------------------
# PRINCIPAL
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Coleta ampla de famílias de patentes (BigQuery).")
    ap.add_argument("--projeto", help="ID do seu projeto no Google Cloud")
    ap.add_argument("--apenas-estimar", action="store_true", help="só estima os GB, não executa nada")
    ap.add_argument("--sem-descricao", action="store_true", help="não mede o relatório descritivo")
    ap.add_argument("--sem-citacoes", action="store_true", help="não coleta citações recebidas")
    ap.add_argument("--amostra", type=int, help="tamanho da amostra (padrão 10.000)")
    ap.add_argument("--anos", type=int, nargs=2, metavar=("INICIO", "FIM"), help="anos de prioridade")
    ap.add_argument("--campo", choices=sorted(CAMPOS_CPC), help="recorte tecnológico")
    ap.add_argument("--titular", help="regex de titular para um grupo extra (opcional)")
    ap.add_argument("--testar-parser", action="store_true", help="testa o separador e sai")
    args, _ = ap.parse_known_args()  # parse_known_args: funciona também dentro do Colab

    if args.testar_parser:
        sys.exit(0 if testar_parser() else 1)

    cfg = dict(CONFIG)
    if args.projeto:
        cfg["projeto_gcp"] = args.projeto
    if args.sem_descricao:
        cfg["incluir_descricao"] = False
    if args.sem_citacoes:
        cfg["incluir_citacoes_futuras"] = False
    if args.amostra:
        cfg["amostra_n"] = args.amostra
    if args.anos:
        cfg["prioridade_inicio"], cfg["prioridade_fim"] = args.anos[0] * 10000 + 101, args.anos[1] * 10000 + 1231
    if args.campo:
        cfg["campo"] = args.campo
    if args.titular:
        cfg["titular_regex"] = args.titular
    if cfg["projeto_gcp"] == "SEU-PROJETO-GCP":
        sys.exit("Informe o projeto: --projeto SEU-PROJETO (ou edite CONFIG['projeto_gcp']).")

    saida = cfg["pasta_saida"]
    os.makedirs(saida, exist_ok=True)
    bq = ConsultorBigQuery(cfg["projeto_gcp"], os.path.join(saida, "cache"),
                           cfg["limite_gb_por_consulta"], cfg["limite_gb_total"], args.apenas_estimar)

    refs = ler_referencias(cfg["arquivo_referencias"])
    sql_a, params_a = montar_sql_familias(cfg, refs)
    df_a = bq.consultar(sql_a, params_a, "A_familias")

    familias = sorted(df_a["family_id"].unique()) if df_a is not None else ["0"]
    # (no modo estimativa a lista é fictícia: o custo não depende dela)

    sql_b, params_b = montar_sql_reivindicacoes(cfg, familias)
    df_b = bq.consultar(sql_b, params_b, "B_reivindicacoes")

    df_c = None
    if cfg["incluir_citacoes_futuras"]:
        sql_c, params_c = montar_sql_citacoes(familias)
        df_c = bq.consultar(sql_c, params_c, "C_citacoes")

    if args.apenas_estimar:
        print(f"\nTOTAL estimado: {bq.total_gb:,.1f} GB (cota gratuita: 1.000 GB/mês). Nada foi cobrado.")
        return

    print("\nProcessando reivindicações...")
    dados, textos = processar(df_a, df_b, df_c, cfg)

    print("\nSalvando:")
    salvar_csv(dados, os.path.join(saida, "dados_familias.csv"))
    dist = distribuicao_populacao(df_a)
    if len(dist):
        salvar_csv(dist, os.path.join(saida, "distribuicao_populacao.csv"))
    if len(textos):
        salvar_csv(textos[["family_id", "pub_reivindicacoes", "fonte_reivindicacoes",
                           "reivindicacoes_truncadas", "reivindicacoes_texto"]],
                   os.path.join(saida, "reivindicacoes_texto.csv"))
        val = dados[dados["tem_texto_ingles"]].drop_duplicates("family_id")
        val = val.sample(n=min(40, len(val)), random_state=int(cfg["semente"]))
        val = val[["family_id", "pub_reivindicacoes", "metodo_parse", "n_reivindicacoes",
                   "n_independentes", "palavras_reiv1", "tipo_reiv1", "reiv1_formula_markush",
                   "reiv1_inicio"]].assign(conferido_ok="", observacao="")
        salvar_csv(val, os.path.join(saida, "validacao_parser.csv"))

    meta = dict(cfg)
    meta.update(cpc_incluir=CAMPOS_CPC[cfg["campo"]],
                data_coleta=datetime.now().isoformat(timespec="seconds"),
                gb_processados=round(bq.total_gb, 1),
                n_referencias=len(refs),
                n_populacao=(int(dados["n_populacao"].dropna().iloc[0])
                             if dados["n_populacao"].notna().any() else None),
                fonte="Google Patents Public Data (BigQuery)")
    with open(os.path.join(saida, "parametros_coleta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  -> {os.path.join(saida, 'parametros_coleta.json')}")

    resumo(dados)


if __name__ == "__main__":
    main()
