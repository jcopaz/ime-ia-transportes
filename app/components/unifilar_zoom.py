# =============================================================================
# components/unifilar_zoom.py — Unifilar de risco (aba 🗺️ Unifilar)
#
# O Python monta um JSON por ramal; unifilar_zoom.html desenha com ECharts (cópia local
# em components/vendor, funciona sem internet): em cima o trecho corrido do ramal inteiro,
# embaixo os ativos do range escolhido, ligados pela mesma barra de seleção. A navegação
# acontece toda no navegador, sem recarregar a página.
#
# Fontes: risco_ml_atual.csv (cor = chance de falha do km), risco_ativos_atual.csv
# (tamanho = defeitos abertos) e risco_falhas_atual.csv (o que, como e por que falhou).
# O modo de falha é só para leitura na tela: não entra no modelo.
# =============================================================================

# region ====================== SESSÃO 1: Imports & Constantes =================
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from core.exportacao import gerar_excel_bytes
from core.glossarios import nome_ramal
from core.risco_ml import FAIXAS, motivos_lista, trechos_do_recorte

TEMPLATE = Path(__file__).with_suffix(".html")
ECHARTS = Path(__file__).parent / "vendor" / "echarts-5.4.3.min.js"
TODOS = "Todos os ramais"

NIVEL_DA_FAIXA = {"Top 5%": "alto", "Top 5–10%": "medio", "Top 10–20%": "atencao", "Demais": "normal"}
PESO_NIVEL = {"alto": 3, "medio": 2, "atencao": 1, "normal": 0}
ROTULO_NIVEL = {"alto": "Alta", "medio": "Média", "atencao": "Atenção"}

AFASTA_MESMO_KM = 0.008      # bolhas de ativos no mesmo km exato não ficam uma sobre a outra
PESO_FALHA_NA_ORDEM = 5
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
         "setembro", "outubro", "novembro", "dezembro"]
# endregion


# region ====================== SESSÃO 2: Dados do ramal =======================
def tamanho_bolha(notas: int) -> int:
    """Diâmetro em px: cresce com a raiz das notas, entre 12 e 44 (cabe na raia do gráfico de ativos)."""
    return int(round(min(44, max(12, 12 + math.sqrt(max(notas, 0)) * 5))))


def raia(nome: str) -> str:
    """Linha do gráfico de ativos."""
    return "AMV" if nome.startswith("AMV") else "Linhas" if nome.startswith("Linha") else "Outros"


def resumo_modo(falhas: list[dict]) -> tuple[str, bool]:
    """Frase com o modo de falha mais comum do km; True quando o mesmo defeito se repete."""
    defeito, vezes = Counter(f["defeito"] for f in falhas).most_common(1)[0]
    total = len(falhas)
    if total == 1:
        frase = f"1 falha: {defeito}."
    elif vezes == 1:
        frase = f"{total} falhas, cada uma de um tipo."
    else:
        frase = f"{vezes} de {total} falhas foram {defeito}."
    causas = Counter(f["causa_6m"] for f in falhas if f["causa_6m"])
    if causas:
        frase += f" Causa mais comum: {causas.most_common(1)[0][0]}."
    return frase, vezes >= 2 and vezes / total >= 0.5


def _local(patio: str) -> str:
    if not patio:
        return ""
    return f"Trecho {patio}" if "–" in patio else f"Pátio {patio}"


def _ordenar_ativos(d: pd.DataFrame) -> pd.DataFrame:
    """Por onde começar: ativos reais antes de pátio/trecho genérico; depois notas abertas + 5 × falhas."""
    d = d.assign(_peso=d["notas_abertas"] + PESO_FALHA_NA_ORDEM * d["falhas_12m_ativo"])
    d = d.sort_values(["seg", "generico", "_peso", "km"], ascending=[True, True, False, True], kind="mergesort")
    d["ordem"] = d.groupby("seg").cumcount() + 1
    return d.drop(columns="_peso")


def _pontos(recorte: pd.DataFrame, ativos: pd.DataFrame) -> list[dict]:
    """Só há ponto onde há sinal: ativos em km das faixas de risco e ativos com falha no último ano."""
    nivel = recorte.set_index("seg")["faixa"].map(NIVEL_DA_FAIXA)
    d = ativos[ativos["seg"].isin(nivel.index)].copy()
    d["nivel"] = d["seg"].map(nivel)
    d = d[(d["nivel"] != "normal") | (d["falhas_12m_ativo"] > 0)]
    if d.empty:
        return []
    d = _ordenar_ativos(d)
    d["x"] = d["km"] + d.groupby(["seg", "km"]).cumcount() * AFASTA_MESMO_KM
    return [{"x": round(float(r.x), 4), "km": round(float(r.km), 3), "seg": int(r.seg), "nome": r.nome_ativo,
             "generico": bool(r.generico), "notas": int(r.notas_abertas), "falhas": int(r.falhas_12m_ativo),
             "nivel": r.nivel, "ultimo": r.ultimo_defeito or "", "ordem": int(r.ordem), "raia": raia(r.nome_ativo),
             "tam": tamanho_bolha(int(r.notas_abertas)),
             "pulsa": "alta" if r.nivel == "alto" else "media" if r.nivel == "medio" and r.falhas_12m_ativo > 0 else ""}
            for r in d.sort_values("x").itertuples()]


def _falhas(falhas: pd.DataFrame, segs) -> list[dict]:
    """Falhas do último ano nos km do recorte, da mais recente para a mais antiga em cada km."""
    if falhas.empty:
        return []
    return [{"km": round(float(r.km), 3), "seg": int(r.seg), "data": r.data_txt, "defeito": r.defeito, "ativo": r.ativo,
             "fratura": r.gatilho == "Fratura", "restricao": r.restricao, "texto": r.texto_nota,
             "local_fratura": r.local_fratura, "lado": r.lado_fratura, "thp": float(r.thp_via_h), "analise": r.analise,
             "causa_6m": r.causa_6m, "causa_raiz": r.causa_raiz, "porques": r.porques}
            for r in falhas[falhas["seg"].isin(segs)].itertuples()]


def _patios(recorte: pd.DataFrame) -> list[dict]:
    """Um rótulo no meio de cada sequência de km com o mesmo pátio ('–' indica trecho entre pátios)."""
    d = recorte.sort_values("seg")
    d = d[d["patio"].ne("") & ~d["patio"].str.contains("–")]
    if d.empty:
        return []
    bloco = (d["patio"].ne(d["patio"].shift()) | d["seg"].diff().ne(1)).cumsum()
    return [{"km": float(g["seg"].mean() + 0.5), "nome": f"Pátio {g['patio'].iloc[0]}"} for _, g in d.groupby(bloco)]


def _mes_por_extenso(ref) -> str:
    try:
        t = pd.Timestamp(ref)
        return f"{MESES[t.month - 1]} de {t.year}"
    except (ValueError, TypeError):
        return "—"


def montar_dados(recorte: pd.DataFrame, ativos: pd.DataFrame, falhas: pd.DataFrame, ramal: str, meta: dict) -> dict:
    """JSON do ramal: tudo o que a página precisa para desenhar e dar zoom sem voltar ao Python."""
    pontos = _pontos(recorte, ativos)
    lista_falhas = _falhas(falhas, recorte["seg"])
    com_sinal = {p["seg"] for p in pontos} | {f["seg"] for f in lista_falhas}
    d = recorte[(recorte["faixa"] != "Demais") | recorte["seg"].isin(com_sinal)].sort_values("posicao")
    ordem = 0
    trechos = []
    for r in d.itertuples():
        nivel = NIVEL_DA_FAIXA[r.faixa]
        ordem += nivel != "normal"
        do_km = [f for f in lista_falhas if f["seg"] == r.seg]
        modo, repetido = resumo_modo(do_km) if do_km else ("", False)
        trechos.append({"seg": int(r.seg), "nivel": nivel, "ordem": ordem if nivel != "normal" else None,
                        "local": _local(r.patio), "porque": " · ".join(motivos_lista(r._asdict())),
                        "acao": r.acao_sugerida, "posicao": int(r.posicao), "percentil": float(r.percentil_top),
                        "indice": float(r.indice_risco), "pos_score": int(r.posicao_sentinel),
                        "modo": modo, "repetido": repetido})
    return {"nome": nome_ramal(ramal, "completo"),
            "km0": int(recorte["seg"].min()), "km1": int(recorte["seg"].max()) + 1,
            "mes": _mes_por_extenso(meta.get("mes_referencia")), "versao": meta.get("versao_modelo", "—"),
            "trechos": trechos, "pontos": pontos, "falhas": lista_falhas, "sem_ativos": ativos.empty,
            "patios": _patios(recorte)}


def pagina_html(dados: dict) -> str:
    # "<" escapado: um texto do Excel com </script> não pode encerrar o bloco de dados
    js = json.dumps(dados, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__ECHARTS__*/", ECHARTS.read_text(encoding="utf-8"))
    return html.replace("/*__DADOS__*/null", js)
# endregion


# region ====================== SESSÃO 3: Programação (Excel) ==================
def tabela_programacao(recorte: pd.DataFrame, ativos: pd.DataFrame) -> pd.DataFrame:
    """Trechos das três faixas de risco, do mais para o menos urgente."""
    t = recorte[recorte["faixa"].isin(FAIXAS[:3])].sort_values("posicao")
    primeiro = {}
    if len(ativos):
        a = _ordenar_ativos(ativos[ativos["seg"].isin(t["seg"]) & ativos["ramal"].isin(t["ramal"])])
        primeiro = a[a["ordem"] == 1].set_index(["ramal", "seg"])["nome_ativo"].to_dict()
    return pd.DataFrame({
        "Ramal": [nome_ramal(r, "completo") for r in t["ramal"]],
        "KM": [f"{a:.0f}–{b:.0f}" for a, b in zip(t["km_ini"], t["km_fim"])],
        "Local": [_local(p) for p in t["patio"]],
        "Chance de falha": [ROTULO_NIVEL[NIVEL_DA_FAIXA[f]] for f in t["faixa"]],
        "Por quê": [" · ".join(motivos_lista(r)) for _, r in t.iterrows()],
        "Defeitos abertos": t["abertas"].astype(int).to_numpy(),
        "O que fazer": t["acao_sugerida"].to_numpy(),
        "Começar por": [primeiro.get((r, s), "") for r, s in zip(t["ramal"], t["seg"])],
    })


def _botao_excel(tabela: pd.DataFrame, meta: dict, chave: str) -> None:
    if tabela.empty:
        return
    st.download_button(
        f"⬇️ Baixar programação (Excel) — {len(tabela)} trecho(s)",
        data=gerar_excel_bytes(tabela, sheet_name="Programação"),
        file_name=f"programacao_risco_{str(meta.get('mes_referencia', ''))[:7]}_{datetime.now():%Y%m%d_%H%M}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"prog_xlsx_{chave}")
# endregion


# region ====================== SESSÃO 4: Entrada pública ======================
def _ramal_padrao(df_risco: pd.DataFrame, ramais: list[str]) -> str:
    """Abre no ramal com mais km de chance alta."""
    alta = df_risco[df_risco["ramal"].isin(ramais) & (df_risco["faixa"] == FAIXAS[0])]["ramal"].value_counts()
    return alta.index[0] if len(alta) else ramais[0]


def recorte_do_filtro(base: pd.DataFrame, filtros: dict) -> dict:
    """
    O que a barra lateral realmente estreitou. Trecho e pátio vêm com tudo marcado por padrão:
    só contam quando alguém desmarca um item. `base` = notas já filtradas por centro e ramal.
    """
    grupo = None
    for coluna, chave in (("trecho", "trechos"), ("origem", "patios")):
        escolhidos = filtros.get(chave) or []
        if escolhidos and coluna in base.columns and set(base[coluna].dropna()) - set(escolhidos):
            grupo = coluna
            break
    km = None
    if filtros.get("filtro_km_ativo"):
        ini, fim = filtros.get("km_ini"), filtros.get("km_fim")
        km = (float("-inf") if ini is None else float(ini), float("inf") if fim is None else float(fim))
    return {"grupo": grupo, "km": km}


def faixa_km(d: pd.DataFrame, recorte: dict) -> list[tuple] | None:
    """
    Intervalos de km a mostrar; None = ramal inteiro. Com trecho ou pátio escolhido, um intervalo
    por item (pelas notas dele): o que fica entre dois trechos distantes não entra.
    """
    grupo = recorte.get("grupo")
    if grupo and "km_real" in d.columns and grupo in d.columns:
        km = pd.to_numeric(d["km_real"], errors="coerce")
        g = km.groupby(d[grupo]).agg(["min", "max"]).dropna()
        if len(g):
            return [(float(a), float(b)) for a, b in g.to_numpy()]
    return [recorte["km"]] if recorte.get("km") else None


def render_unifilar_zoom(df_risco: pd.DataFrame | None, meta: dict, ativos: pd.DataFrame, falhas: pd.DataFrame,
                         df_local: pd.DataFrame, gerencia: str, filtro_local: dict | None = None) -> None:
    """
    Args:
        df_risco: ranking da malha (core.risco_ml.carregar_risco()[0]).
        meta:     metadados do ranking.
        ativos:   core.risco_ml.carregar_ativos().
        falhas:   core.risco_ml.carregar_falhas_detalhe().
        df_local: notas da gerência filtradas só por local (ramal, trecho, pátio, KM):
                  definem quais ramais e km aparecem. Datas e prioridade não mudam esta tela.
        gerencia: sigla (chaves dos widgets).
        filtro_local: recorte_do_filtro(); vazio = ramal inteiro.
    """
    filtro_local = filtro_local or {}
    if df_risco is None:
        st.warning("Ranking de risco não encontrado. No Sentinel_ML, rode `python -m src.pontuar`.")
        return
    ramais = [r for r in sorted(df_local["ramal"].dropna().unique()) if (df_risco["ramal"] == r).any()]
    if not ramais:
        st.info("Nenhum ramal deste recorte tem trechos no ranking de risco.")
        return
    if meta.get("desatualizado"):
        st.warning(f"Este ranking é de {_mes_por_extenso(meta.get('mes_referencia'))}. Atualize as bases e rode "
                   "o `pontuar` para ver o mês atual.")
    if ativos.empty:
        st.warning("Lista de ativos não encontrada. No Sentinel_ML, rode `python -m src.pontuar`.")

    opcoes = [TODOS] + ramais
    escolha = st.selectbox("🚂 Ramal", opcoes, index=opcoes.index(_ramal_padrao(df_risco, ramais)),
                           format_func=lambda s: s if s == TODOS else nome_ramal(s, "completo"),
                           key=f"unif_zoom_ramal_{gerencia}")
    if escolha == TODOS:
        st.info("Escolha um ramal para ver o unifilar. O botão abaixo baixa a programação de todos os "
                "ramais deste recorte.")
        partes = [trechos_do_recorte(df_risco, r, faixa_km(df_local[df_local["ramal"] == r], filtro_local)) for r in ramais]
        recorte = pd.concat(partes, ignore_index=True)
        _botao_excel(tabela_programacao(recorte, ativos), meta, f"{gerencia}_todos")
        return

    recorte = trechos_do_recorte(df_risco, escolha, faixa_km(df_local[df_local["ramal"] == escolha], filtro_local))
    if recorte.empty:
        st.info("Este ramal não tem trechos no ranking dentro do recorte escolhido.")
        return
    a = ativos[ativos["ramal"] == escolha] if len(ativos) else ativos
    f = falhas[falhas["ramal"] == escolha] if len(falhas) else falhas
    st.iframe(pagina_html(montar_dados(recorte, a, f, escolha, meta)), height="content",
              alt="Unifilar de risco")
    _botao_excel(tabela_programacao(recorte, a), meta, f"{gerencia}_{escolha}")
# endregion
