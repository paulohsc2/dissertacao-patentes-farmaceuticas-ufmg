-- Execução das buscas do Quadro 6 (Google Patents Public Data, famílias simples DOCDB)
WITH pub AS (
  SELECT family_id, priority_date,
    ARRAY(SELECT c.code FROM UNNEST(cpc) c) AS cpcs,
    LOWER(CONCAT(IFNULL((SELECT STRING_AGG(t.text,' ') FROM UNNEST(title_localized) t),''),' ',
                 IFNULL((SELECT STRING_AGG(a.text,' ') FROM UNNEST(abstract_localized) a),''))) AS txt
  FROM `patents-public-data.patents.publications`
  WHERE priority_date >= 19900101
    AND EXISTS (SELECT 1 FROM UNNEST(cpc) c WHERE c.code LIKE 'C07D209%' OR c.code LIKE 'A61K31/404%' OR c.code LIKE 'A61P35/02%'
                OR c.code LIKE 'A61K39/215%' OR c.code LIKE 'C07K14/165%' OR c.code LIKE 'C07K2319%')
),
fam AS (
  SELECT family_id, MIN(priority_date) AS prio,
    LOGICAL_OR(EXISTS(SELECT 1 FROM UNNEST(cpcs) c WHERE c LIKE 'C07D209%' OR c LIKE 'A61K31/404%' OR c LIKE 'A61P35/02%')) AS cpc_ind,
    LOGICAL_OR(EXISTS(SELECT 1 FROM UNNEST(cpcs) c WHERE c LIKE 'A61K39/215%' OR c LIKE 'C07K14/165%' OR c LIKE 'C07K2319%')) AS cpc_vac,
    LOGICAL_OR(REGEXP_CONTAINS(txt, r'indol') AND REGEXP_CONTAINS(txt, r'leuk|leukaem|leucem')) AS kw_ind,
    LOGICAL_OR(REGEXP_CONTAINS(txt, r'\brbd\b|receptor[- ]binding domain') AND REGEXP_CONTAINS(txt, r'nucleocaps')
               AND REGEXP_CONTAINS(txt, r'fusion|chimer|quimer')) AS kw_vac
  FROM pub GROUP BY family_id
)
SELECT DIV(prio, 10000) AS ano,
  COUNTIF(cpc_ind AND kw_ind) AS indois_leucemia,
  COUNTIF(cpc_vac AND kw_vac) AS vacina_rbd_n
FROM fam WHERE (cpc_ind AND kw_ind) OR (cpc_vac AND kw_vac)
GROUP BY ano ORDER BY ano
