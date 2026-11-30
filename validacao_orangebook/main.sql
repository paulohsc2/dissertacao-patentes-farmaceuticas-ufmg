WITH ob AS (
  SELECT REGEXP_REPLACE(patent_no, r'[^0-9]', '') AS pn,
         MAX(CAST(drug_substance_flag AS INT64)) AS ds,
         MAX(CAST(drug_product_flag AS INT64)) AS dp
  FROM `patents-public-data.ebi_chembl.product_patents_*`
  GROUP BY pn
),
p AS (
  SELECT family_id, publication_number, country_code, kind_code, priority_date,
         REGEXP_EXTRACT(publication_number, r'^US-0*(\d+)-') AS usnum,
         (SELECT LOGICAL_OR(REGEXP_CONTAINS(c.code, r'^(A61K|C07G|C07K|C12M|C12N|C12P|C12Q|C12R|C12S)') AND NOT STARTS_WITH(c.code, 'A61K8/')) FROM UNNEST(cpc) c) AS campo,
         (SELECT SUBSTR(c.code,1,4) FROM UNNEST(cpc) c WHERE c.first LIMIT 1) AS cpc4,
         (SELECT a.name FROM UNNEST(assignee_harmonized) a LIMIT 1) AS tit
  FROM `patents-public-data.patents.publications`
  WHERE family_id != '-1'
),
f AS (
  SELECT family_id,
    MIN(IF(priority_date > 0, priority_date, NULL)) AS prio,
    COUNT(DISTINCT IF(country_code != 'WO', country_code, NULL)) AS n_esc,
    COUNT(DISTINCT IF(country_code IN ('EP','US','JP','CN','KR'), country_code, NULL)) AS ip5,
    LOGICAL_OR(country_code IN ('WO','EP','US') AND STARTS_WITH(kind_code,'A')) AS elig,
    LOGICAL_OR(campo) AS campo,
    LOGICAL_OR(country_code = 'US' AND STARTS_WITH(kind_code,'B')) AS us_conc,
    ARRAY_AGG(IF(country_code='US' AND STARTS_WITH(kind_code,'B'), tit, NULL) IGNORE NULLS LIMIT 1)[SAFE_OFFSET(0)] AS tit_us,
    ARRAY_AGG(IF(country_code='US', cpc4, NULL) IGNORE NULLS LIMIT 1)[SAFE_OFFSET(0)] AS cpc4_us,
    ARRAY_AGG(cpc4 IGNORE NULLS LIMIT 1)[SAFE_OFFSET(0)] AS cpc4_any,
    ARRAY_AGG(IF(country_code='US' AND STARTS_WITH(kind_code,'B'), usnum, NULL) IGNORE NULLS) AS usnums,
    COUNT(DISTINCT IF(country_code NOT IN ('WO','EP'), country_code, NULL)) AS n_nac
  FROM p GROUP BY family_id
),
fob AS (
  SELECT f.family_id, MAX(ob.ds) AS ob_ds, MAX(ob.dp) AS ob_dp
  FROM f, UNNEST(f.usnums) u JOIN ob ON ob.pn = u
  GROUP BY f.family_id
)
SELECT f.family_id, DIV(f.prio,10000) AS ano, f.n_esc, f.ip5, f.n_nac, f.tit_us AS tit,
       COALESCE(f.cpc4_us, f.cpc4_any) AS cpc4,
       fob.family_id IS NOT NULL AS ob, fob.ob_ds, fob.ob_dp
FROM f LEFT JOIN fob USING (family_id)
WHERE f.elig AND f.campo AND f.us_conc AND f.prio BETWEEN 20010101 AND 20161231
