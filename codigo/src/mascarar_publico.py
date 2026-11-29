"""
Gera a versão PÚBLICA (mascarada) das saídas do app, para a demonstração no GitHub/Streamlit.

Lê   outputs/app/  (risco_ml_atual.csv, risco_ativos_atual.csv, risco_falhas_atual.csv,
                    risco_ml_meta.json, modelo_em_acao.pkl) e outputs/tabelas/ (2 tabelas agregadas)
Grava outputs/app_publico/  (mesmos nomes; NUNCA o modelo treinado .joblib)

Máscara:
  - ramais  -> R01..Rnn (ordem embaralhada com semente fixa)
  - pátios  -> P01..Pnn (idem); entre-pátios "P03–P04"
  - km      -> deslocado por ramal (km - menor km do ramal): distâncias preservadas, km absoluto não
  - sem latitude/longitude, sem TPLNR, sem número de nota
  - textos livres (texto da nota, causa raiz, porquês) removidos; "KMxxx - " retirado do último defeito
  - ativos renomeados por tipo e ordem no ramal (AMV 01, Linha 1, ...)
Depois de gerar, procura nos arquivos de saída qualquer código real de ramal/pátio e falha se achar.

Uso: python -m src.mascarar_publico
"""
import json
import re
import shutil

import numpy as np
import pandas as pd

from . import config as C

ORIG = C.RAIZ / "outputs" / "app"
TAB = C.RAIZ / "outputs" / "tabelas"
DEST = C.RAIZ / "outputs" / "app_publico"
SEMENTE = 20261130
TRAVESSAO = "–"


def mapa_ramais(ramais) -> dict:
    rs = sorted(set(ramais))
    ordem = np.random.default_rng(SEMENTE).permutation(len(rs))
    return {r: f"R{i + 1:02d}" for r, i in zip(rs, ordem)}


def mapa_patios(valores) -> dict:
    codigos = sorted({p.strip() for v in valores if isinstance(v, str) and v.strip()
                      for p in v.split(TRAVESSAO) if p.strip()})
    ordem = np.random.default_rng(SEMENTE + 1).permutation(len(codigos))
    return {c: f"P{i + 1:03d}" for c, i in zip(codigos, ordem)}


def sem_siglas(s: pd.Series) -> pd.Series:
    """Texto de catálogo de defeito: 'FLP' (folga de livre passagem) por extenso."""
    return s.fillna("").astype(str).str.replace(r"\bFLP\b", "Folga de livre passagem", regex=True)


def troca_patio(v, mp):
    if not isinstance(v, str) or not v.strip():
        return ""
    return TRAVESSAO.join(mp.get(p.strip(), "P??") for p in v.split(TRAVESSAO))


def tipo_ativo(nome: str) -> str:
    n = str(nome).strip()
    for tipo in ("AMV", "Linha", "Desvio", "Pátio", "Trecho", "PN", "Ponte", "Viaduto", "Túnel"):
        if n.upper().startswith(tipo.upper()):
            return tipo
    return "Ativo"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "tabelas").mkdir(exist_ok=True)
    risco = pd.read_csv(ORIG / "risco_ml_atual.csv")
    ativos = pd.read_csv(ORIG / "risco_ativos_atual.csv")
    falhas = pd.read_csv(ORIG / "risco_falhas_atual.csv")
    pac = pd.read_pickle(ORIG / "modelo_em_acao.pkl")

    todos_ramais = set(risco["ramal"]) | set(ativos["ramal"]) | set(falhas["ramal"]) | set(pac["chave"]["ramal"])
    mr = mapa_ramais(todos_ramais)
    mp = mapa_patios(risco["patio"])
    desloc = risco.groupby("ramal")["km_ini"].min().apply(np.floor).to_dict()
    off = lambda r: desloc.get(r, 0.0)

    # ---- ranking ----
    r = risco.drop(columns=["lat", "lon"], errors="ignore").copy()
    r["km_ini"] = r["km_ini"] - r["ramal"].map(off)
    r["km_fim"] = r["km_fim"] - r["ramal"].map(off)
    r["patio"] = r["patio"].map(lambda v: troca_patio(v, mp))
    r["ramal"] = r["ramal"].map(mr)
    r.to_csv(DEST / "risco_ml_atual.csv", index=False)

    # ---- ativos ----
    a = ativos.drop(columns=["tplnr"], errors="ignore").copy()
    a["seg"] = (a["seg"] - a["ramal"].map(off)).astype(int)
    a["km"] = (a["km"] - a["ramal"].map(off)).round(3)
    a["_tipo"] = a["nome_ativo"].map(tipo_ativo)
    a = a.sort_values(["ramal", "km"])
    novo_nome = {}
    for (ram, tipo), g in a[~a["generico"]].groupby(["ramal", "_tipo"]):
        for i, nome in enumerate(dict.fromkeys(g["nome_ativo"]), start=1):
            novo_nome[(ram, nome)] = f"{tipo} {i:02d}" if tipo != "Linha" else f"Linha {i}"
    a["nome_ativo"] = [("Sem ativo específico" if gen else novo_nome.get((ram, nome), "Ativo"))
                       for ram, nome, gen in zip(a["ramal"], a["nome_ativo"], a["generico"])]
    a["ultimo_defeito"] = ""      # texto livre da nota (siglas de pátio, datas, km real): não é publicado
    a["ramal"] = a["ramal"].map(mr)
    a.drop(columns=["_tipo"]).to_csv(DEST / "risco_ativos_atual.csv", index=False)

    # ---- falhas (detalhe) ----
    f = falhas.copy()
    f["ativo"] = [novo_nome.get((ram, nome), tipo_ativo(nome) if isinstance(nome, str) and nome else "")
                  for ram, nome in zip(f["ramal"], f["ativo"])]
    f["seg"] = (f["seg"] - f["ramal"].map(off)).astype(int)
    f["km"] = (f["km"] - f["ramal"].map(off)).round(3)
    f["nota"] = np.nan
    f["defeito"] = sem_siglas(f["defeito"])
    for c in ("texto_nota", "causa_raiz", "porques"):
        f[c] = ""
    f["ramal"] = f["ramal"].map(mr)
    f.to_csv(DEST / "risco_falhas_atual.csv", index=False)

    # ---- pacote "Como o modelo funciona" (SHAP, replay) ----
    ren = {f"ramal_{k}": f"ramal_{v}" for k, v in mr.items()}
    p = dict(pac)
    p["X"] = pac["X"].rename(columns=ren)
    p["shap"] = pac["shap"].rename(columns=ren)
    for k in ("rotulos", "medianas_malha"):
        if isinstance(pac.get(k), dict):
            p[k] = {ren.get(c, c): v for c, v in pac[k].items()}
    ch = pac["chave"].copy()
    ch["seg"] = (ch["seg"] - ch["ramal"].map(off)).astype(int)
    ch["ramal"] = ch["ramal"].map(mr)
    p["chave"] = ch
    rp = pac["replay"].copy()
    rp["seg"] = (rp["seg"] - rp["ramal"].map(off)).astype(int)
    rp["ramal"] = rp["ramal"].map(mr)
    p["replay"] = rp
    rf = pac["replay_falhas"].copy()
    rf["seg"] = (rf["seg"] - rf["ramal"].map(off)).astype(int)
    rf["km"] = (rf["km"] - rf["ramal"].map(off)).round(3)
    rf["ramal"] = rf["ramal"].map(mr)
    rf["defeito"] = sem_siglas(rf["defeito"])
    p["replay_falhas"] = rf
    pd.to_pickle(p, DEST / "modelo_em_acao.pkl")

    # ---- metadados e tabelas agregadas ----
    shutil.copy(ORIG / "risco_ml_meta.json", DEST / "risco_ml_meta.json")
    shutil.copy(TAB / "desempenho_modelos.csv", DEST / "tabelas" / "desempenho_modelos.csv")
    shutil.copy(TAB / "resumo_avaliacao.json", DEST / "tabelas" / "resumo_avaliacao.json")

    # ---- verificação: nenhum código real nos arquivos de saída ----
    proibidos = sorted(set(mr) | set(mp), key=len, reverse=True)
    achados = []
    for arq in DEST.rglob("*"):
        if arq.suffix in (".csv", ".json"):
            texto = arq.read_text(encoding="utf-8")
        elif arq.suffix == ".pkl":
            q = pd.read_pickle(arq)
            texto = " ".join(str(list(v.columns)) + v.astype(str).to_csv() if hasattr(v, "columns") else str(v)
                             for v in q.values())
        else:
            continue
        for cod in proibidos:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(cod)}(?![A-Za-z0-9])", texto):
                achados.append((arq.name, cod))
    print(f"ramais: {len(mr)} · pátios: {len(mp)} · trechos: {len(r)} · ativos: {len(a)} · falhas: {len(f)}")
    if achados:
        print("ATENÇÃO, códigos reais encontrados na saída:", sorted(set(achados))[:40])
        raise SystemExit(1)
    print("verificação: nenhum código real de ramal ou pátio na saída")


if __name__ == "__main__":
    main()
