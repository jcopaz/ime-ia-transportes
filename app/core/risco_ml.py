# =============================================================================
# core/risco_ml.py — Camada de dados do Risco ML (versão pública)
#
# Mesma lógica da ferramenta original, lendo só os arquivos MASCARADOS de app/dados
# (ramais R01..R27, pátios P001.., km deslocado por ramal, sem textos livres),
# gerados por codigo/src/mascarar_publico.py. Sem banco de dados.
#
# Regras do risco:
#   - resolução fixa de 1 km: trecho = [km_ini, km_fim);
#   - o ranking é da malha inteira no mês de referência: recortes de ramal / trecho
#     NÃO recalculam o risco, só escolhem o que é exibido.
# =============================================================================

# region ====================== SESSÃO 1: Imports & Constantes =================
import json
import math
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core.glossarios import normalizar_ramal

# Versão pública: dados MASCARADOS em app/dados (gerados por codigo/src/mascarar_publico.py)
PASTA_APP_ML = Path(__file__).resolve().parents[1] / "dados"
PASTA_TABELAS_ML = PASTA_APP_ML / "tabelas"

DISCIPLINA_RISCO = "RISCO_ML"
DISCIPLINA_RASF_VP = "RASF_VP"
DIAS_RANKING_VELHO = 45

FAIXAS = ["Top 5%", "Top 5–10%", "Top 10–20%", "Demais"]
CORES_FAIXA = {"Top 5%": "#b4440e", "Top 5–10%": "#e8913a", "Top 10–20%": "#f6d6a3", "Demais": "#e5e7eb"}
# Gravidade da faixa (0 = pior): usada para escolher o "pior trecho" de um bin
ORDEM_FAIXA = {f: i for i, f in enumerate(FAIXAS)}
FAIXAS_TOP10 = ("Top 5%", "Top 5–10%")
FAIXAS_TOP20 = ("Top 5%", "Top 5–10%", "Top 10–20%")

AVISO_FILTROS = ("O risco não muda com os filtros de período, prioridade ou família: ele é calculado "
                 "com todas as notas e falhas até o mês de referência.")
AVISO_ESCALA = ("A faixa de risco ordena os trechos pela chance de falha nos próximos 90 dias. "
                "Não é probabilidade: serve para priorizar.")

_COLS_NUM = ["posicao", "km_ini", "km_fim", "indice_risco", "percentil_top", "score_sentinel",
             "posicao_sentinel", "falhas_12m", "falhas_36m", "dias_desde_falha", "viz_falhas_12m",
             "notas_12m", "alta_prio_12m", "abertas", "abertas_alta_prio", "abertas_mais_12m", "tem_amv"]
# endregion


# region ====================== SESSÃO 2: Leitura do ranking ===================
def _ler_local_risco():
    arq = PASTA_APP_ML / "risco_ml_atual.csv"
    df = pd.read_csv(arq)
    meta_arq = PASTA_APP_ML / "risco_ml_meta.json"
    meta = json.loads(meta_arq.read_text(encoding="utf-8")) if meta_arq.exists() else {}
    return df, meta


def _padronizar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in _COLS_NUM:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ramal"] = df["ramal"].astype(str).map(normalizar_ramal)
    for c in ("motivo_1", "motivo_2", "motivo_3", "acao_sugerida", "familia_dominante", "patio"):
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    df["faixa"] = df["faixa"].where(df["faixa"].isin(FAIXAS), "Demais")
    df["cor"] = df["faixa"].map(CORES_FAIXA)
    # linhas sem km/posição não localizam trecho: descartadas (defensivo; o uploader já rejeita)
    df = df.dropna(subset=["km_ini", "km_fim", "posicao", "indice_risco"])
    df["seg"] = np.floor(df["km_ini"]).astype(int)
    return df.sort_values("posicao").reset_index(drop=True)


@st.cache_data(ttl=300, show_spinner=False)
def _carregar_cache(versao_local: float):
    # versao_local = mtime do CSV: SEM "_" no nome de propósito — o st.cache_data ignora
    # parâmetros com "_" e o ranking regerado pelo pontuar não apareceria por até 5 min.
    try:
        df, meta = _ler_local_risco()
    except FileNotFoundError:
        return None, {"fonte": "nenhuma", "erro": "arquivo não encontrado"}
    fonte = "dados mascarados (versão pública)"
    meta = dict(meta)
    meta["fonte"] = fonte
    return _padronizar(df), meta


def carregar_risco(mes=None):
    """
    Devolve (df_trechos, meta). df_trechos: uma linha por trecho de 1 km da malha com
    ramal (normalizado), km_ini, km_fim, seg, posicao, faixa, cor, indice_risco,
    posicao_sentinel, abertas, abertas_mais_12m, abertas_alta_prio, falhas_12m,
    falhas_36m, motivo_1..3, acao_sugerida, familia_dominante, patio...
    meta: dados do ranking + 'fonte', 'idade_dias', 'desatualizado'.
    df_trechos = None quando não há ranking disponível (meta['erro'] explica).
    `mes` (AAAA-MM) filtra mes_referencia quando a fonte tiver mais de um mês.
    """
    arq = PASTA_APP_ML / "risco_ml_atual.csv"
    df, meta = _carregar_cache(arq.stat().st_mtime if arq.exists() else 0.0)
    if df is None:
        return None, meta
    if mes and "mes_referencia" in df.columns:
        df = df[df["mes_referencia"].astype(str).str[:7] == str(mes)[:7]]
    meta = dict(meta)
    ref = meta.get("mes_referencia") or (str(df["mes_referencia"].iloc[0]) if "mes_referencia" in df.columns
                                         and len(df) else None)
    meta["mes_referencia"] = ref
    try:
        meta["idade_dias"] = (date.today() - pd.Timestamp(ref).date()).days
    except Exception:
        meta["idade_dias"] = None
    meta["desatualizado"] = False      # versão pública: foto fixa do mês de referência
    return df, meta
# endregion


# region ====================== SESSÃO 2b: Ativos e resultados do estudo =======
@st.cache_data(show_spinner=False)
def _ativos_cache(versao_local: float) -> pd.DataFrame:
    d = pd.read_csv(PASTA_APP_ML / "risco_ativos_atual.csv")
    d["ramal"] = d["ramal"].astype(str).map(normalizar_ramal)
    d["ultimo_defeito"] = d["ultimo_defeito"].fillna("").astype(str)
    return d


def carregar_ativos() -> pd.DataFrame:
    """Ativos com nota aberta ou falha no último ano, por km (vazio se o pontuar ainda não gerou o arquivo)."""
    arq = PASTA_APP_ML / "risco_ativos_atual.csv"
    return _ativos_cache(arq.stat().st_mtime) if arq.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def _falhas_detalhe_cache(versao_local: float) -> pd.DataFrame:
    d = pd.read_csv(PASTA_APP_ML / "risco_falhas_atual.csv")
    d["ramal"] = d["ramal"].astype(str).map(normalizar_ramal)
    textos = ["defeito", "ativo", "gatilho", "restricao", "texto_nota", "local_fratura", "lado_fratura", "analise",
              "causa_6m", "causa_raiz", "porques"]
    d[textos] = d[textos].fillna("").astype(str)
    d["thp_via_h"] = pd.to_numeric(d["thp_via_h"], errors="coerce").fillna(0)
    d["data_txt"] = pd.to_datetime(d["data"]).dt.strftime("%d/%m/%Y")
    return d


def carregar_falhas_detalhe() -> pd.DataFrame:
    """Falhas do último ano com o que, como e por que falhou (vazio se o pontuar ainda não gerou o arquivo)."""
    arq = PASTA_APP_ML / "risco_falhas_atual.csv"
    return _falhas_detalhe_cache(arq.stat().st_mtime) if arq.exists() else pd.DataFrame()


def carregar_resultados_estudo() -> dict | None:
    """
    Captura em 90 dias no período de prova, lida das tabelas do Sentinel_ML:
    {"modelo", "regra_simples", "contagem", "criterio_atual", "teste": "2025-01-01 a 2026-07-01"}.
    """
    try:
        t = pd.read_csv(PASTA_TABELAS_ML / "desempenho_modelos.csv", encoding="utf-8-sig").set_index("Método")
        col = t["Captura 90d top 10% teste (%)"]
        resumo = json.loads((PASTA_TABELAS_ML / "resumo_avaliacao.json").read_text(encoding="utf-8"))
        return {"modelo": float(col["Modelo completo"]), "regra_simples": float(col["Melhor histórico (H3)"]),
                "contagem": float(col["Contagem de anomalias"]),
                "criterio_atual": float(col["Score Sentinel (aproximado)"]),
                "teste": resumo["periodos"]["teste"]["meses"]}
    except (OSError, KeyError, ValueError):
        return None
# endregion




# region ====================== SESSÃO 4: Mapeamento KM ↔ trecho ===============
def trechos_do_recorte(df_risco: pd.DataFrame, ramal: str, faixas_km=None) -> pd.DataFrame:
    """
    Trechos do ramal exibidos no recorte. `faixas_km` = lista de (km_lo, km_hi) dos
    trechos/pátios selecionados no multiselect; um trecho de 1 km entra se cruzar
    algum intervalo. A posição "no recorte" é recalculada; a da malha não muda.
    """
    r = df_risco[df_risco["ramal"] == normalizar_ramal(ramal)].copy()
    if faixas_km:
        ok = np.zeros(len(r), dtype=bool)
        for lo, hi in faixas_km:
            ok |= (r["km_fim"].to_numpy() > lo) & (r["km_ini"].to_numpy() <= hi)
        r = r[ok]
    r = r.sort_values("posicao").reset_index(drop=True)
    r["posicao_recorte"] = np.arange(1, len(r) + 1)
    return r


def faixa_de_km(df_ramal: pd.DataFrame, kms) -> pd.Series:
    """Faixa do trecho que contém cada km (km_ini <= km < km_fim); '' se o km não tem trecho."""
    if df_ramal is None or df_ramal.empty:
        return pd.Series([""] * len(kms))
    mapa = df_ramal.set_index("seg")["faixa"]
    segs = np.floor(pd.to_numeric(pd.Series(kms), errors="coerce"))
    return segs.map(lambda s: mapa.get(int(s), "") if pd.notna(s) else "").reset_index(drop=True)


def linha_de_km(df_ramal: pd.DataFrame, km):
    """Linha (Series) do trecho que contém o km, ou None."""
    if df_ramal is None or df_ramal.empty or km is None or (isinstance(km, float) and math.isnan(km)):
        return None
    m = df_ramal[df_ramal["seg"] == int(math.floor(km))]
    return None if m.empty else m.iloc[0]


def agregar_por_bin(df_ramal: pd.DataFrame, bin_km: float) -> pd.DataFrame:
    """
    Células da faixa de risco. Janela < 1 km → células de 1 km (o risco não finge ser mais
    fino). Janela ≥ 1 km → um bin por janela, cor do PIOR trecho do bin (maior indice_risco),
    com a lista de trechos do bin. Colunas: km_lo, km_hi, faixa, cor, pior (Series da linha), trechos (df).
    """
    if df_ramal.empty:
        return pd.DataFrame(columns=["km_lo", "km_hi", "faixa", "cor", "pior", "trechos"])
    if bin_km < 1:
        return pd.DataFrame([{"km_lo": float(r["km_ini"]), "km_hi": float(r["km_fim"]), "faixa": r["faixa"],
                              "cor": r["cor"], "pior": r, "trechos": None}
                             for _, r in df_ramal.iterrows()])
    d = df_ramal.assign(_bin=(df_ramal["km_ini"] // bin_km) * bin_km)
    linhas = []
    for b, g in d.groupby("_bin"):
        pior = g.sort_values("indice_risco", ascending=False).iloc[0]
        linhas.append({"km_lo": float(b), "km_hi": float(b + bin_km), "faixa": pior["faixa"],
                       "cor": CORES_FAIXA[pior["faixa"]], "pior": pior,
                       "trechos": g.sort_values("km_ini")})
    return pd.DataFrame(linhas)


def motivos_lista(linha) -> list[str]:
    return [m for m in (linha.get("motivo_1", ""), linha.get("motivo_2", ""), linha.get("motivo_3", ""))
            if isinstance(m, str) and m.strip()]
# endregion
