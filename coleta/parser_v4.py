# -*- coding: utf-8 -*-
"""Separação e classificação de reivindicações — versão 4."""
import re
import numpy as np

RE_CANCEL = re.compile(r'(?:(\d{1,3})\s*\.?\s*[-–]\s*)?(\d{1,3})\s*\.?\s*-?\s*\((?:canceled|cancelled|cancel+ed|deleted)\)\.?',
                       re.I)
RE_INICIO = re.compile(r'(?:^|(?<=[\s:]))(\d{1,3})\s{0,2}(?:\.\s?-|[.)\-–])\s+(?=["“(\[]?[A-Z(])')

RE_DEPENDENTE = re.compile(
    r"\bclaims?\s*(?:no\.?\s*)?\d+"
    r"|\b(?:any|one)\s+(?:one\s+)?of\s+(?:the\s+)?(?:preceding|previous|foregoing|above|prior)\s+claims"
    r"|\b(?:any\s+)?(?:preceding|previous|foregoing)\s+claims?\b",
    re.I,
)
RE_MARKUSH = re.compile(r"\bformulae?\s*\(?\s*[IVX]{1,4}[a-z]?\s*\)?", re.I)


def contar_palavras(s):
    return len(re.findall(r"\S+", s)) if isinstance(s, str) else 0


def separar_reivindicacoes(texto):
    if not isinstance(texto, str) or not texto.strip():
        return [], "vazio"
    # remove faixas de reivindicações canceladas e define o primeiro número válido
    texto = re.sub(r'[ \t\r\f\v]+', ' ', texto)
    texto = re.sub(r' ?\n[\n ]*', '\n', texto)
    canc = set()
    if re.search(r'cancel|delet', texto, re.I):
        for m in RE_CANCEL.finditer(texto):
            a = int(m.group(1)) if m.group(1) else int(m.group(2))
            b = int(m.group(2))
            if 0 < b - a < 500:
                canc.update(range(a, b + 1))
            else:
                canc.add(b)
        limpo = RE_CANCEL.sub(' ', texto)
    else:
        limpo = texto
    cands = list(RE_INICIO.finditer(limpo))
    if cands:
        esperado = 1
        while esperado in canc:
            esperado += 1
        inicios = []
        for m in cands:
            if int(m.group(1)) == esperado:
                inicios.append((m.start(), m.end()))
                esperado += 1
                while esperado in canc:
                    esperado += 1
        if not inicios:  # numeração não começa em 1 nem após canceladas: usa o primeiro número
            esperado = int(cands[0].group(1))
            for m in cands:
                if int(m.group(1)) == esperado:
                    inicios.append((m.start(), m.end()))
                    esperado += 1
                    while esperado in canc:
                        esperado += 1
        partes = []
        for i, (_, fim) in enumerate(inicios):
            prox = inicios[i + 1][0] if i + 1 < len(inicios) else len(limpo)
            partes.append(" ".join(limpo[fim:prox].split()))
        partes = [p for p in partes if p]
        if partes:
            return partes, "numeracao"
    linhas = [" ".join(l.split()) for l in re.split(r"\n+", limpo) if len(l.strip()) > 20]
    if len(linhas) >= 2:
        return linhas, "linhas"
    return [" ".join(limpo.split())], "texto_unico"


W = r"(?:[\w\-,/()'’.]+ )"  # palavra genérica (adjetivos, nomes químicos etc.)
TREAT = (r"(?:treat|prevent|prophyla|ameliorat|inhibit|reduc|alleviat|manag|suppress|delay|improv|enhanc|induc|"
         r"modulat|stimulat|protect|vaccinat|immuniz|immunis|lower|decreas|increas|restor|promot|cur|combat|"
         r"therap|attenuat|slow|block|elicit|providing an? (?:immune|therap))")
PROC = (r"(?:prepar|produc|manufactur|making|synthes|obtain|purif|isolat|formulat|cultur|express|generat|"
        r"extract|ferment|crystalli|encapsulat|recover|engineer|construct|transform|conjugat|coat|stabiliz|"
        r"steriliz|freez|dry|lyophil|remov|separat|convert|deriv)")
REGRAS = [
    ("uso_medico", [
        r"\bfor (?:the )?use (?:in|as|for)\b", r"^(?:the )?use of\b",
        r"^(?:in an? \w+, )?(?:a |an |the )?" + W + r"{0,3}(?:method|process|regimen) (?:of|for) (?:the )?" + TREAT,
    ]),
    ("processo", [
        r"^(?:a |an |the )?" + W + r"{0,3}(?:process|method|procedure) (?:of|for) (?:the )?(?:\w+ ){0,2}" + PROC,
        r"^(?:a |an |the )?(?:\w+ ){0,2}(?:manufacturing|production|preparation|preparing|synthesis|synthetic|"
        r"purification|extraction) (?:method|process)",
        r"^(?:a |an |the )?" + W + r"{0,2}process\b",
    ]),
    ("diagnostico", [
        r"^(?:a |an |the )?" + W + r"{0,3}(?:method|process|assay|kit|test) (?:of|for) (?:the )?(?:\w+ ){0,2}"
        r"(?:diagnos|detect|determin|identify|identif|screen|predict|assess|measur|monitor|quantif|evaluat|"
        r"prognos|stratif|imag|estimat|analyz|analys|test)",
        r"^(?:a |an |the )?" + W + r"{0,3}(?:biomarker|probe|primer|assay|imaging agent|contrast agent|diagnostic)",
    ]),
    ("uso_medico", [r"^(?:a |an |the )?" + W + r"{0,3}method\b.{0,250}\badminist"]),
    ("forma_solida_sal", [
        r"^(?:a |an |the )?" + W + r"{0,3}(?:crystalline|crystal|polymorph|amorphous|co-?crystal|solid form|"
        r"(?:\w+ )?salt|hydrate|solvate|anhydrate|polymorphic form|solid[- ]state form)s?\b",
    ]),
    ("composicao", [
        r"^(?:a |an |the )?(?:[\w\-,]+ ){0,4}(?:composition|formulation|combination|kit|vaccine|cosmetic|"
        r"medicament|dosage form|tablet|capsule)s?\b",
    ]),
    ("dispositivo_material", [
        r"^(?:a |an |the )?(?:[\w\-,]+ ){0,3}(?:apparatus|device|system|instrument|machine|equipment|pump|chamber|scanner|reader|cartridge)\b",
    ]),
    ("composto", [
        r"^(?:a |an |the )?" + W + r"{0,4}(?:compound|compounds|derivative|derivatives|conjugate|analog|analogue|"
        r"prodrug|ester|small molecule|substance)s?\b",
        r"^(?:a |an |the )?" + W + r"{0,6}(?:according to|of|having|represented by|selected from)(?: the)?"
        r"(?: general)? (?:formula|structure|structural formula)",
        r"^\(?[a-z0-9]*[\d()\[\],'’-]{2,}[\w()\[\],'’-]*(?:yl|ine|ide|ate|one|ol|ane|ene|amide|acid)\b",
    ]),
    ("biologico", [
        r"^(?:a |an |the )?" + W + r"{0,6}(?:antibody|antibodies|antigen|binding (?:protein|molecule|domain|fragment)|"
        r"polypeptide|peptide|protein|enzyme|polymerase|receptor|tcr|nucleic acid|polynucleotide|oligonucleotide|"
        r"sirna|shrna|mirna|rna|dna|aptamer|vector|cassette|plasmid|virus|viral|bacteri\w*|phage|strain|cell|cells|"
        r"cell line|hybridoma|construct|gene|sequence|organism|microorganism|plant|seed|germplasm|mouse|rodent|"
        r"animal|transgenic|probiotic|lactobacill\w*|yeast|tissue|organoid|exosome|vesicle|platelet|stem)s?\b",
        r"^(?:a |an |the )?\S*(?:peptide|protein|body|mab|cept|kine)\b",
    ]),
    ("composicao", [
        r"^(?:a |an |the )?" + W + r"{0,10}(?:composition|formulation|dosage form|unit dose|tablet|capsule|kit|"
        r"combination|preparation|vaccine|emulsion|suspension|medicament|medicine|drug|cream|gel|ointment|lotion|"
        r"powder|granule|granulate|pellet|solution|spray|patch|film|foam|depot|particle|nanoparticle|"
        r"microparticle|microsphere|nanocluster|liposome|micelle|agent|supplement|food|beverage|feed|extract|"
        r"mixture|product|cosmetic|delivery system|carrier|adjuvant|excipient)s?\b",
    ]),
    ("dispositivo_material", [
        r"^(?:a |an |the )?" + W + r"{0,8}(?:apparatus|device|implant|system|instrument|biomaterial|material|"
        r"scaffold|matrix|membrane|sensor|element|array|chip|electrode|catheter|stent|syringe|inhaler|applicator|"
        r"dressing|container|machine|equipment|tool|assembly|hydrogel|polymer|copolymer|resin|fiber|fibre|"
        r"medium)s?\b",
    ]),
    ("metodo_outro", [r"^(?:in an? \w+, )?(?:a |an |the )?" + W + r"{0,3}(?:method|process|use|procedure|technique)\b"]),
]
REGRAS = [(n, [re.compile(r) for r in rs]) for n, rs in REGRAS]


RE_DISP_INICIO = re.compile(r"^(?:a |an |the )?(?:[\w\-,]+ ){0,4}(?:apparatus|device|system|instrument|machine|"
                            r"equipment|pump|chamber|scanner|reader|cartridge|implant|catheter|stent|syringe|"
                            r"inhaler|sensor|biosensor|chip|electrode)s?\b(?!.{0,40}\bmethod\b)")
RE_METODO_INICIO = re.compile(r"^(?:in an? \w+, )?(?:a |an |the )?(?:[\w\-]+ ){0,2}(?:method|process|use|procedure|"
                              r"technique)s?\b")


def classificar_tipo(reiv):
    s = reiv.strip().lstrip("\"“'").lower()
    s = re.sub(r"^(?:what is claimed is|we claim|i claim|claims?)\s*:?\s*", "", s)
    s = re.sub(r"^\d{1,3}\s*(?:\.\s?-|[.)\-–])\s*", "", s)
    ini = s[:320]
    if RE_DISP_INICIO.search(ini[:120]):
        return "dispositivo_material"
    metodo = bool(RE_METODO_INICIO.search(ini))
    for nome, rxs in REGRAS:
        if metodo and nome in ("biologico", "composto", "composicao", "dispositivo_material", "forma_solida_sal"):
            continue
        if any(rx.search(ini) for rx in rxs):
            return nome
    return "outro"


def medir_reivindicacoes(texto):
    partes, metodo = separar_reivindicacoes(texto)
    res = {"metodo_parse": metodo, "n_reivindicacoes": np.nan, "n_independentes": np.nan,
           "palavras_reiv1": np.nan, "palavras_menor_indep": np.nan, "palavras_media_indep": np.nan,
           "palavras_total_reiv": np.nan, "tipo_reiv1": None, "reiv1_formula_markush": None,
           "parse_suspeito": True, "reiv1_inicio": None}
    if not partes:
        return res
    dep = [bool(RE_DEPENDENTE.search(p)) for p in partes]
    dep[0] = False
    pal = [contar_palavras(p) for p in partes]
    pal_ind = [w for w, d in zip(pal, dep) if not d]
    res.update(
        n_reivindicacoes=len(partes), n_independentes=len(pal_ind), palavras_reiv1=pal[0],
        palavras_menor_indep=min(pal_ind), palavras_media_indep=round(float(np.mean(pal_ind)), 1),
        palavras_total_reiv=sum(pal), tipo_reiv1=classificar_tipo(partes[0]),
        reiv1_formula_markush=bool(RE_MARKUSH.search(partes[0])),
        parse_suspeito=(metodo != "numeracao") or (len(partes) == 1 and contar_palavras(texto) > 600),
        reiv1_inicio=partes[0][:400],
    )
    return res
