# =============================================================================
# components/modelo_em_acao.py — Aba "🧠 Como o modelo funciona" (Sentinel Risco ML)
#
# Seis etapas em português simples: a pergunta, o que ele olha, como aprende, se
# acertou (números das tabelas do Sentinel_ML), por que este trecho (SHAP real) e
# os limites. Em "Para quem quiser ir mais fundo": simulador "E se…?" e replay.
#
# Entradas (geradas por `python -m src.pontuar` no Sentinel_ML, pasta outputs\app):
#   modelo_operacional.joblib (modelo do ranking do mês) · modelo_em_acao.pkl (X, SHAP, replay)
# Requer scikit-learn na MESMA versão do Sentinel_ML (requirements.txt).
# =============================================================================

# region ====================== SESSÃO 1: Imports & Constantes =================
import math
import time

import numpy as np
import pandas as pd
import streamlit as st

try:
    from streamlit_echarts import st_echarts, JsCode
    ECHARTS_OK = True
except ImportError:
    ECHARTS_OK = False

from core.glossarios import nome_ramal
from core.risco_ml import CORES_FAIXA, FAIXAS, PASTA_APP_ML, carregar_resultados_estudo, trechos_do_recorte

# Desenho das células de 1 km no replay (copiado de components/unifilar.py da ferramenta original)
_JS_RENDER_FAIXA = (
    "function(params, api){"
    "var a = api.coord([api.value(0), api.value(2)]);"
    "var b = api.coord([api.value(1), api.value(2)]);"
    "var h = api.size([0, 1])[1] * 0.9;"
    "var cs = params.coordSys;"
    "var x0 = Math.max(a[0], cs.x), x1 = Math.min(b[0], cs.x + cs.width);"
    "if (x1 <= x0) { return; }"
    "return {type: 'rect', shape: {x: x0, y: a[1] - h / 2, width: Math.max(x1 - x0 - 0.6, 0.6), height: h},"
    " style: api.style({stroke: 'rgba(255,255,255,0.9)', lineWidth: 0.6})};"
    "}"
)

COR_PRIMARIA = "#1e3a5f"
COR_SOBE = "#dc2626"      # aumenta o risco
COR_DESCE = "#16a34a"     # reduz o risco
COR_SCORE = "#0891b2"     # score atual do Sentinel

# Variáveis do simulador: (coluna, rótulo, máximo mínimo do controle)
VARIAVEIS_SIMULADOR = [
    ("abertas", "📋 Notas abertas", 60),
    ("abertas_alta_prio", "🔴 Notas abertas de alta prioridade", 20),
    ("abertas_mais_12m", "⏳ Notas abertas há mais de 12 meses", 40),
    ("notas_12m", "🔍 Anomalias registradas nos últimos 12 meses", 60),
    ("falhas_3m", "⚠️ Falhas nos últimos 3 meses", 5),
    ("falhas_12m", "⚠️ Falhas nos últimos 12 meses", 10),
    ("dias_desde_falha", "📅 Dias desde a última falha (1500 = nenhuma desde 2023)", 1500),
]
MESES_PT = {1: "jan", 2: "fev", 3: "mar", 4: "abr", 5: "mai", 6: "jun",
            7: "jul", 8: "ago", 9: "set", 10: "out", 11: "nov", 12: "dez"}

_TOOLTIP = {
    "trigger": "item", "backgroundColor": "rgba(255,255,255,0.98)", "borderColor": COR_PRIMARIA,
    "borderWidth": 2, "padding": [10, 14], "textStyle": {"color": "#1f2937", "fontSize": 12},
    "extraCssText": "box-shadow:0 6px 20px rgba(0,0,0,0.15);border-radius:10px;max-width:340px;",
}
# endregion


# region ====================== SESSÃO 2: Dados =================================
def _versao(nome: str) -> float:
    arq = PASTA_APP_ML / nome
    return arq.stat().st_mtime if arq.exists() else 0.0


@st.cache_resource(show_spinner="Carregando o modelo...")
def _carregar_modelo(versao: float):
    """Modelo do ranking do mês (RandomForest) — um por processo (cache_resource)."""
    import joblib
    return joblib.load(PASTA_APP_ML / "modelo_operacional.joblib")


@st.cache_data(show_spinner=False)
def _carregar_pacote(versao: float) -> dict:
    p = pd.read_pickle(PASTA_APP_ML / "modelo_em_acao.pkl")
    p["chave"]["_i"] = np.arange(len(p["chave"]))
    # Replay: posição de cada trecho no ranking de cada mês (modelo e score atual)
    r = p["replay"].copy()
    n_mes = r.groupby("t")["seg"].transform("size")
    corte = np.floor(p["top_fracao"] * n_mes + 1e-9)
    for col, novo in (("score_modelo", "top_modelo"), ("score_sentinel", "top_sentinel")):
        pos = r.groupby("t")[col].rank(ascending=False, method="first")
        r[novo] = pos <= corte
    p["replay"] = r
    return p


def _fmt_valor(var: str, v: float) -> str:
    if var == "dias_desde_falha":
        return "nenhuma desde 2023" if v >= 1500 else f"{v:.0f} dias"
    if var.startswith("ramal_") or var == "tem_amv":
        return "sim" if v >= 0.5 else "não"
    return f"{v:,.0f}".replace(",", ".") if float(v).is_integer() else f"{v:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
# endregion


# region ====================== SESSÃO 3: Seleção de ramal / trecho ===========
def _seletor_trecho(df_risco: pd.DataFrame, df_ref: pd.DataFrame, gerencia: str):
    """Ramal (nome completo) e trecho de 1 km do recorte da gerência, do mais arriscado ao menos."""
    ramais = [r for r in sorted(df_ref["ramal"].dropna().unique()) if (df_risco["ramal"] == r).any()]
    if not ramais:
        st.info("Nenhum ramal desta gerência tem trechos no ranking de risco.")
        return None, None
    # padrão: o ramal com mais trechos no Top 10%
    contagem = df_risco[df_risco["ramal"].isin(ramais) & df_risco["faixa"].isin(FAIXAS[:2])]["ramal"].value_counts()
    padrao = contagem.index[0] if len(contagem) else ramais[0]
    c1, c2 = st.columns([1, 2])
    ramal = c1.selectbox("🚂 Ramal", ramais, index=ramais.index(padrao), format_func=lambda s: nome_ramal(s, "completo"),
                         key=f"mea_ramal_{gerencia}")
    ref = df_ref[df_ref["ramal"] == ramal]
    km = pd.to_numeric(ref.get("km_real"), errors="coerce").dropna() if "km_real" in ref.columns else pd.Series(dtype=float)
    faixas_km = [(float(km.min()), float(km.max()))] if len(km) else None
    recorte = trechos_do_recorte(df_risco, ramal, faixas_km)
    if recorte.empty:
        st.info("Este ramal não tem trechos no ranking dentro do trecho que a gerência cobre.")
        return ramal, None
    opcoes = {f"KM {r.km_ini:.0f}–{r.km_fim:.0f} · {r.faixa} · {int(r.posicao)}º da malha": i
              for i, r in recorte.iterrows()}
    escolha = c2.selectbox("📍 Trecho de 1 km (do maior para o menor risco)", list(opcoes),
                           key=f"mea_trecho_{gerencia}_{ramal}")
    return ramal, recorte.loc[opcoes[escolha]]
# endregion


# region ====================== SESSÃO 5: Simulador "E se…?" ====================
def _aplicar_cenario(chave: str, valores: dict | None) -> None:
    """Callback dos botões: guarda o cenário como padrão e descarta o estado dos controles."""
    if valores is None:
        st.session_state.pop(f"_sim_cenario_{chave}", None)
    else:
        st.session_state[f"_sim_cenario_{chave}"] = valores
    for var, _, _ in VARIAVEIS_SIMULADOR:
        st.session_state.pop(f"sim_{var}_{chave}", None)


def _simulador(trecho: pd.Series, pacote: dict, modelo_pac: dict, df_risco: pd.DataFrame, chave: str) -> None:
    ch = pacote["chave"]
    linha = ch[(ch["ramal"] == trecho["ramal"]) & (ch["seg"] == int(trecho["seg"]))]
    if linha.empty:
        return
    x_real = pacote["X"].iloc[int(linha["_i"].iloc[0])].copy()
    vars_ok = [(v, r, m) for v, r, m in VARIAVEIS_SIMULADOR if v in x_real.index]
    cenario = st.session_state.get(f"_sim_cenario_{chave}", {})

    b1, b2, b3 = st.columns(3)
    b1.button("🔧 E se fizermos a manutenção?", key=f"sim_btn_manut_{chave}", use_container_width=True,
              help="Zera as notas abertas do trecho (todas, alta prioridade e antigas).",
              on_click=_aplicar_cenario, args=(chave, {"abertas": 0, "abertas_alta_prio": 0, "abertas_mais_12m": 0}))
    b2.button("⚠️ E se acontecer uma falha hoje?", key=f"sim_btn_falha_{chave}", use_container_width=True,
              help="+1 falha nos últimos 3 e 12 meses e 0 dia desde a última falha.",
              on_click=_aplicar_cenario, args=(chave, {
                  "falhas_3m": float(x_real.get("falhas_3m", 0)) + 1,
                  "falhas_12m": float(x_real.get("falhas_12m", 0)) + 1, "dias_desde_falha": 0}))
    b3.button("↺ Voltar ao real", key=f"sim_btn_real_{chave}", use_container_width=True,
              on_click=_aplicar_cenario, args=(chave, None))

    x = x_real.copy()
    cols = st.columns(2)
    for k, (var, rotulo, maximo) in enumerate(vars_ok):
        real = float(x_real[var])
        teto = int(max(maximo, math.ceil(real * 2), 1)) if var != "dias_desde_falha" else 1500
        valor = int(min(max(cenario.get(var, real), 0), teto))
        x[var] = cols[k % 2].slider(f"{rotulo} — real: {_fmt_valor(var, real)}", 0, teto, valor,
                                    key=f"sim_{var}_{chave}")
    # Coerência entre variáveis (o modelo nunca viu combinações impossíveis)
    x["abertas_alta_prio"] = min(x.get("abertas_alta_prio", 0), x.get("abertas", 0))
    x["abertas_mais_12m"] = min(x.get("abertas_mais_12m", 0), x.get("abertas", 0))
    if "falhas_12m" in x.index:
        x["falhas_12m"] = max(x["falhas_12m"], x.get("falhas_3m", 0))
        if "falhas_36m" in x.index:
            x["falhas_36m"] = max(float(x_real["falhas_36m"]) + (x["falhas_12m"] - float(x_real["falhas_12m"])),
                                  x["falhas_12m"])
        if x["falhas_12m"] > 0 and x.get("dias_desde_falha", 0) >= 1500:
            x["dias_desde_falha"] = 364     # há falha em 12 meses → não pode ser "nenhuma desde 2023"
    if "notas_3m" in x.index and "notas_12m" in x.index:
        x["notas_3m"] = min(x["notas_3m"], x["notas_12m"])

    modelo, colunas = modelo_pac["modelo"], modelo_pac["colunas"]
    t0 = time.perf_counter()
    novo = float(modelo.predict_proba(pd.DataFrame([x[colunas].astype(float)]))[0, 1])
    ms = (time.perf_counter() - t0) * 1000
    real_idx = float(trecho["indice_risco"])
    outros = df_risco.loc[~((df_risco["ramal"] == trecho["ramal"]) & (df_risco["seg"] == trecho["seg"])),
                          "indice_risco"].to_numpy()
    n = len(outros) + 1
    pos_nova = int((outros > novo).sum()) + 1
    pct = pos_nova / n * 100
    faixa_nova = "Top 5%" if pct <= 5 else "Top 5–10%" if pct <= 10 else "Top 10–20%" if pct <= 20 else "Demais"
    delta_pos = int(trecho["posicao"]) - pos_nova

    st.markdown("---")
    c1, c2, c3 = st.columns([1, 1, 1.2])
    c1.metric("Hoje", f"{real_idx:.2f}".replace(".", ","), f"{int(trecho['posicao'])}º · {trecho['faixa']}",
              delta_color="off")
    c2.metric("Simulado", f"{novo:.2f}".replace(".", ","),
              f"{pos_nova}º · {faixa_nova}" + (f" ({'▲' if delta_pos > 0 else '▼'} {abs(delta_pos)} posições)"
                                                if delta_pos else ""),
              delta_color="inverse" if delta_pos > 0 else ("normal" if delta_pos < 0 else "off"))
    c3.markdown(
        f"<div style='background:linear-gradient(145deg,#ffffff 0%,#f8fafc 100%);border:1px solid #e5e7eb;"
        f"border-left:4px solid {CORES_FAIXA[faixa_nova]};padding:12px 14px;border-radius:12px;'>"
        f"<div style='font-size:0.8rem;color:#6b7280;'>Resposta do modelo</div>"
        f"<div style='font-size:0.95rem;color:#1f2937;'>"
        + ("Sem mudança — mexa nos controles ou use um botão acima." if abs(novo - real_idx) < 1e-9 else
           f"O trecho <b>{'sobe' if delta_pos > 0 else 'desce' if delta_pos < 0 else 'fica'}</b> "
           f"{'para' if delta_pos else 'em'} <b>{pos_nova}º</b> da malha (<b>{faixa_nova}</b>).")
        + f"</div><div style='font-size:0.72rem;color:#9ca3af;margin-top:4px;'>Random Forest de 500 árvores · "
          f"recalculado em {ms:.0f} ms</div></div>", unsafe_allow_html=True)

    # Escada de risco da malha: todos os trechos ordenados + Hoje × Simulado
    todos = np.sort(df_risco["indice_risco"].to_numpy())[::-1]
    pontos = [[i + 1, round(float(v), 4)] for i, v in enumerate(todos)]
    corte10 = int(math.floor(0.10 * len(todos)))
    option = {
        "tooltip": {**_TOOLTIP, "trigger": "axis",
                    "formatter": JsCode("function(p){ var d=p[0].data; return d[0]+'º da malha · índice '+d[1].toFixed(2); }").js_code},
        "grid": {"left": 50, "right": 30, "top": 30, "bottom": 45},
        "xAxis": {"type": "value", "name": "Posição na malha (1 = maior risco)", "nameLocation": "middle",
                  "nameGap": 28, "min": 1, "max": len(todos), "inverse": False,
                  "axisLabel": {"color": "#374151"}, "splitLine": {"show": False}},
        "yAxis": {"type": "value", "name": "Índice de risco", "min": 0, "max": 1,
                  "axisLabel": {"color": "#374151"}, "splitLine": {"lineStyle": {"color": "#e5e7eb", "type": "dashed"}}},
        "series": [
            {"type": "line", "data": pontos, "showSymbol": False, "lineStyle": {"color": "#94a3b8", "width": 2},
             "areaStyle": {"color": "rgba(148,163,184,0.15)"},
             "markArea": {"silent": True, "itemStyle": {"color": "rgba(180,68,14,0.08)"},
                          "label": {"show": True, "position": "insideTop", "color": "#b4440e", "fontSize": 11},
                          "data": [[{"name": "Top 10%", "xAxis": 1}, {"xAxis": corte10}]]}},
            {"type": "effectScatter", "name": "Simulado", "z": 5, "symbolSize": 16,
             "rippleEffect": {"period": 3, "scale": 2.5, "brushType": "stroke"},
             "itemStyle": {"color": CORES_FAIXA[faixa_nova], "borderColor": "#1f2937", "borderWidth": 1.5},
             "label": {"show": True, "formatter": "Simulado", "position": "top", "fontWeight": "bold"},
             "data": [[pos_nova, round(novo, 4)]]},
            {"type": "scatter", "name": "Hoje", "z": 4, "symbolSize": 12, "symbol": "diamond",
             "itemStyle": {"color": "#ffffff", "borderColor": COR_PRIMARIA, "borderWidth": 2},
             "label": {"show": True, "formatter": "Hoje", "position": "bottom", "color": COR_PRIMARIA},
             "data": [[int(trecho["posicao"]), round(real_idx, 4)]]},
        ],
    }
    st.markdown("**Escada de risco da malha** — os "
                f"{len(todos):,} trechos ordenados; o ponto pulsante é o trecho simulado".replace(",", "."))
    st_echarts(option, height="300px", key=f"mea_escada_{chave}")
    st.caption("⚠️ Simulação didática: muda só as variáveis do próprio trecho (os vizinhos e o resto da malha "
               "ficam como estão) e usa o mesmo modelo do ranking do mês.")
# endregion


# region ====================== SESSÃO 6: Replay do teste ========================
def _recarregar() -> None:
    """
    Recarrega só a aba (fragmento) quando possível — o replay anima mês a mês sem
    refazer a página inteira. Quando a execução atual é da página inteira (ex.: o
    usuário mexeu num filtro da barra lateral durante a animação), o Streamlit não
    aceita scope="fragment" (StreamlitInvalidLayoutContextError): recarrega a página.
    """
    from streamlit.errors import StreamlitAPIException
    try:
        st.rerun(scope="fragment")
    except StreamlitAPIException:
        st.rerun()


def _replay(pacote: dict, ramal: str, chave: str) -> None:
    r, falhas = pacote["replay"], pacote["replay_falhas"]
    meses = sorted(r["t"].unique())
    rot_mes = [f"{MESES_PT[pd.Timestamp(m).month]}/{pd.Timestamp(m):%y}" for m in meses]
    k_idx, k_play = f"replay_idx_{chave}", f"replay_play_{chave}"
    st.session_state.setdefault(k_idx, 0)

    c1, c2, c3 = st.columns([1, 1, 4])
    if c1.button("▶ Reproduzir" if not st.session_state.get(k_play) else "⏸ Pausar",
                 key=f"replay_btn_{chave}", use_container_width=True, type="primary"):
        st.session_state[k_play] = not st.session_state.get(k_play, False)
        if st.session_state[k_play] and st.session_state[k_idx] >= len(meses) - 1:
            st.session_state[k_idx] = 0
        _recarregar()
    if c2.button("⏮ Início", key=f"replay_ini_{chave}", use_container_width=True):
        st.session_state[k_idx], st.session_state[k_play] = 0, False
        _recarregar()
    idx = c3.select_slider("Mês do ranking (início do mês)", options=list(range(len(meses))),
                           value=st.session_state[k_idx], format_func=lambda i: rot_mes[i],
                           key=f"replay_slider_{chave}_{st.session_state[k_idx]}")
    if idx != st.session_state[k_idx]:
        st.session_state[k_idx] = idx

    t = pd.Timestamp(meses[idx])
    fim = t + pd.Timedelta(days=pacote["horizonte_dias"])
    mes_r = r[r["t"] == t]
    f_mes = falhas[(falhas["data"] >= t) & (falhas["data"] < fim)].merge(
        mes_r[["ramal", "seg", "top_modelo", "top_sentinel"]], on=["ramal", "seg"], how="left")
    f_mes[["top_modelo", "top_sentinel"]] = f_mes[["top_modelo", "top_sentinel"]].fillna(False).astype(bool)

    # Placar da malha inteira neste mês
    n_f = len(f_mes)
    cap_m, cap_s = int(f_mes["top_modelo"].sum()), int(f_mes["top_sentinel"].sum())
    p = lambda a: f"{a / n_f * 100:.0f}%" if n_f else "—"
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Falhas de {t:%d/%m/%Y} a {(fim - pd.Timedelta(days=1)):%d/%m/%Y}", f"{n_f}",
              help="Falhas oficiais de VP na malha nos 90 dias seguintes ao ranking.")
    c2.metric("🧠 Previstas pelo modelo (Top 10%)", f"{cap_m} · {p(cap_m)}")
    c3.metric("📏 Previstas pelo score atual (Top 10%)", f"{cap_s} · {p(cap_s)}")

    # Unifilar do ramal: Top 10% de cada método × falhas que vieram depois
    rr = mes_r[mes_r["ramal"] == ramal]
    ff = f_mes[f_mes["ramal"] == ramal]
    if not rr.empty:
        cat = ["Score atual · Top 10%", "🧠 Modelo · Top 10%", "Falhas nos 90 dias seguintes"]
        celula = lambda df, col, y, cor: [{"value": [float(s), float(s) + 1, y], "itemStyle": {"color": cor}}
                                          for s in df.loc[df[col], "seg"]]
        cel = celula(rr, "top_sentinel", 0, COR_SCORE) + celula(rr, "top_modelo", 1, CORES_FAIXA["Top 5%"])
        pts = []
        for f in ff.itertuples():
            ok = bool(f.top_modelo)
            pts.append({"value": [float(f.km), 2], "symbol": "circle" if ok else "triangle",
                        "symbolSize": 15 if ok else 13,
                        "itemStyle": {"color": COR_DESCE if ok else COR_SOBE, "borderColor": "#fff", "borderWidth": 1.5},
                        "tooltipHTML": (f"<b>{'✅ prevista pelo modelo' if ok else '❌ fora do Top 10% do modelo'}</b>"
                                        f"{' · ✅ score atual' if f.top_sentinel else ' · ❌ score atual'}<br/>"
                                        f"{pd.Timestamp(f.data):%d/%m/%Y} · KM {float(f.km):.1f}<br/>{f.defeito or ''}")})
        km_lo, km_hi = float(rr["seg"].min()), float(rr["seg"].max()) + 1
        option = {
            "tooltip": {**_TOOLTIP, "formatter": JsCode("function(p){ return p.data.tooltipHTML || ''; }").js_code},
            "grid": {"left": 170, "right": 30, "top": 10, "bottom": 50},
            "xAxis": {"type": "value", "min": km_lo, "max": km_hi, "name": "Quilometragem (KM)",
                      "nameLocation": "middle", "nameGap": 28, "axisLabel": {"color": "#374151"},
                      "splitLine": {"lineStyle": {"color": "#e5e7eb", "type": "dashed"}}},
            "yAxis": {"type": "category", "data": cat, "axisLabel": {"color": "#1f2937", "fontWeight": 600},
                      "splitArea": {"show": True, "areaStyle": {"color": ["rgba(248,250,252,1)", "rgba(255,255,255,1)"]}}},
            "series": [
                {"type": "custom", "renderItem": JsCode(_JS_RENDER_FAIXA).js_code,
                 "encode": {"x": [0, 1], "y": 2}, "data": cel, "silent": True},
                {"type": "scatter", "data": pts, "z": 5},
            ],
        }
        st.markdown(f"**{nome_ramal(ramal, 'completo')} — ranking de {rot_mes[idx]} × falhas que vieram depois** "
                    "<span style='color:#6b7280;font-size:0.85rem;'>(● verde = estava no Top 10% do modelo · "
                    "▲ vermelho = não estava)</span>", unsafe_allow_html=True)
        st_echarts(option, height="240px", key=f"replay_unif_{chave}")
        st.caption(f"Neste ramal: {len(ff)} falha(s) nos 90 dias · {int(ff['top_modelo'].sum())} prevista(s) pelo "
                   f"modelo · {int(ff['top_sentinel'].sum())} pelo score atual.")

    # Acerto mês a mês na malha (até o mês atual do replay)
    linhas = []
    for i, m in enumerate(meses[: idx + 1]):
        m = pd.Timestamp(m)
        fm = falhas[(falhas["data"] >= m) & (falhas["data"] < m + pd.Timedelta(days=pacote["horizonte_dias"]))]
        fm = fm.merge(r[r["t"] == m][["ramal", "seg", "top_modelo", "top_sentinel"]], on=["ramal", "seg"], how="left")
        nn = len(fm)
        linhas.append((rot_mes[i], round(fm["top_modelo"].fillna(False).mean() * 100, 1) if nn else None,
                       round(fm["top_sentinel"].fillna(False).mean() * 100, 1) if nn else None))
    option = {
        "tooltip": {**_TOOLTIP, "trigger": "axis"},
        "legend": {"data": ["🧠 Modelo", "📏 Score atual"], "top": 0},
        "grid": {"left": 45, "right": 20, "top": 35, "bottom": 30},
        "xAxis": {"type": "category", "data": [a for a, _, _ in linhas], "axisLabel": {"color": "#374151"}},
        "yAxis": {"type": "value", "min": 0, "max": 100, "name": "% das falhas previstas",
                  "axisLabel": {"color": "#374151", "formatter": "{value}%"},
                  "splitLine": {"lineStyle": {"color": "#e5e7eb", "type": "dashed"}}},
        "series": [
            {"name": "🧠 Modelo", "type": "line", "smooth": True, "symbolSize": 7,
             "data": [b for _, b, _ in linhas], "lineStyle": {"width": 3, "color": CORES_FAIXA["Top 5%"]},
             "itemStyle": {"color": CORES_FAIXA["Top 5%"]}},
            {"name": "📏 Score atual", "type": "line", "smooth": True, "symbolSize": 7,
             "data": [c for _, _, c in linhas], "lineStyle": {"width": 2, "color": COR_SCORE, "type": "dashed"},
             "itemStyle": {"color": COR_SCORE}},
        ],
    }
    st.markdown("**Acerto mês a mês na malha** — % das falhas dos 90 dias seguintes que já estavam no Top 10%")
    st_echarts(option, height="260px", key=f"replay_linha_{chave}")

    # Animação: avança um mês por rerun do fragmento enquanto ▶ estiver ligado
    if st.session_state.get(k_play):
        if idx < len(meses) - 1:
            time.sleep(0.9)
            st.session_state[k_idx] = idx + 1
            _recarregar()
        else:
            st.session_state[k_play] = False

# endregion


# region ====================== SESSÃO 7: As seis etapas ======================
NOMES_ETAPAS = ["A pergunta", "O que ele olha", "Como aprende", "Ele acertou?", "Por que este trecho?", "Limites"]
COR_TITULO = "#13223F"
COR_AUMENTA, COR_DIMINUI = "#B42318", "#2F6FB0"
ESTILO_NIVEL = {"Top 5%": ("Chance alta", "#B42318", "#FFFFFF"), "Top 5–10%": ("Chance média", "#E8833A", "#1B2430"),
                "Top 10–20%": ("Atenção", "#F4D35E", "#1B2430")}
NOMES_FAMILIA = {"trilho": "trilho", "junta": "junta", "solda": "solda", "amv": "AMV", "dormente": "dormente",
                 "geometria": "geometria", "lastro": "lastro", "fixacao": "fixação"}
NOMES_INSPECAO = {"ronda": "ronda", "ultrassom": "ultrassom", "geometria_carro": "carro de geometria",
                  "amv": "inspeção de AMV", "drone": "drone"}
FATORES_POR_TRECHO = 4


def _qtd(n: int, um: str, varios: str) -> str:
    return f"{n} {um if n == 1 else varios}"


def texto_fator(var: str, v: float) -> str:
    """Variável do modelo com o valor do trecho, em português simples (também quando o valor é zero)."""
    n = int(round(v))
    d = _qtd(n, "defeito", "defeitos")
    if var == "tem_amv":
        return "Tem AMV no km" if v > 0 else "Sem AMV no km"
    if var == "dias_desde_falha":
        return "Nenhuma falha desde 2023" if v >= 1500 else f"Última falha há {n} dias"
    if var.startswith("anom_"):
        nome = NOMES_FAMILIA.get(var[5:-4], var[5:-4])
        return f"{d} de {nome} no último ano" if n else f"Nenhum defeito de {nome} no último ano"
    if var.startswith("insp_"):
        nome = NOMES_INSPECAO.get(var[5:-4], var[5:-4])
        return f"{d} achados por {nome} no último ano" if n else f"Nada achado por {nome} no último ano"
    textos = {
        "falhas_3m": (f"{_qtd(n, 'falha', 'falhas')} nos últimos 3 meses", "Nenhuma falha nos últimos 3 meses"),
        "falhas_12m": (f"{_qtd(n, 'falha', 'falhas')} no último ano", "Nenhuma falha no último ano"),
        "falhas_36m": (f"{_qtd(n, 'falha', 'falhas')} desde jan/2023", "Nenhuma falha desde jan/2023"),
        "fraturas_12m": (f"{_qtd(n, 'fratura', 'fraturas')} no último ano", "Nenhuma fratura no último ano"),
        "viz_falhas_12m": (f"{_qtd(n, 'falha', 'falhas')} em kms vizinhos", "Vizinhos sem falha"),
        "viz_notas_12m": (f"{d} em kms vizinhos no último ano", "Vizinhos sem defeito no último ano"),
        "notas_12m": (f"{d} registrados no último ano", "Nenhum defeito registrado no último ano"),
        "notas_3m": (f"{d} nos últimos 3 meses", "Nenhum defeito nos últimos 3 meses"),
        "alta_prio_12m": (f"{d} de alta prioridade no último ano", "Nenhum defeito de alta prioridade no último ano"),
        "abertas": (f"{d} abertos", "Nenhum defeito aberto"),
        "abertas_alta_prio": (f"{d} de alta prioridade abertos", "Nenhum defeito de alta prioridade aberto"),
        "abertas_mais_12m": (f"{d} abertos há mais de 1 ano", "Nenhum defeito aberto há mais de 1 ano"),
        "idade_media_abertas_meses": (f"Defeitos abertos há {n} meses em média", "Sem defeitos abertos antigos"),
    }
    return textos[var][0 if n else 1] if var in textos else var


def _fatores(trecho: pd.Series, pacote: dict) -> list[tuple[str, float]]:
    """Os fatores que mais pesaram no trecho, sem efeito de ramal e mês do ano (não orientam a inspeção)."""
    ch = pacote["chave"]
    linha = ch[(ch["ramal"] == trecho["ramal"]) & (ch["seg"] == int(trecho["seg"]))]
    if linha.empty:
        return []
    i = int(linha["_i"].iloc[0])
    x, contrib = pacote["X"].iloc[i], pacote["shap"].iloc[i]
    contrib = contrib[[c for c in contrib.index if not c.startswith("ramal_") and c != "mes_do_ano"]]
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:FATORES_POR_TRECHO])
    return [(texto_fator(v, float(x[v])), float(c)) for v, c in top.items()]


def frase_de_cada_10(pct: float) -> str:
    """41,5% → '4'; 55,7% → '5 a 6' (sem casa decimal, que não diz nada para quem programa a inspeção)."""
    v = pct / 10
    return str(round(v)) if abs(v - round(v)) <= 0.25 else f"{math.floor(v)} a {math.ceil(v)}"


def frase_resultado(r: dict) -> str:
    """Frase da etapa 4: só afirma o que os números mostram."""
    modelo, regra, atual = r["modelo"], r["regra_simples"], r["criterio_atual"]
    frase = (f"De cada 10 falhas, o modelo teria apontado {frase_de_cada_10(modelo)}; o critério de hoje, "
             f"{frase_de_cada_10(atual)}.")
    simples = "A regra simples &quot;quem falhou, falha de novo&quot;"
    if regra >= modelo:
        frase += f" {simples} apontou tanto quanto o modelo, ou mais."
    elif modelo - regra < 5:
        frase += f" {simples} chega perto do modelo."
    if modelo > atual:
        return frase + " A vantagem do modelo é superar o critério atual e explicar o porquê de cada trecho."
    return frase + " Neste período, o modelo não superou o critério atual; ele ainda explica o porquê de cada trecho."


def _cabecalho(numero: int, rotulo: str, titulo: str, tam: int = 26) -> str:
    return (f"<div style='font-size:13px;font-weight:700;letter-spacing:.5px;text-transform:uppercase;"
            f"color:#7A5A12;'>{numero} · {rotulo}</div>"
            f"<h2 style='margin:6px 0 14px;font-size:{tam}px;line-height:1.25;color:{COR_TITULO};padding:0;'>{titulo}</h2>")


def _cartoes(itens: list[tuple[str, str]], fundo: str = "#FFFFFF", tam_titulo: int = 17) -> str:
    borda = "1px solid #E3E6EB" if fundo == "#FFFFFF" else "none"
    corpo = "".join(
        f"<div style='background:{fundo};border:{borda};border-radius:12px;padding:16px;'>"
        f"<div style='font-size:{tam_titulo}px;font-weight:700;color:{COR_TITULO};margin-bottom:6px;'>{a}</div>"
        f"<div style='font-size:15px;line-height:1.5;color:#3A4556;'>{b}</div></div>" for a, b in itens)
    return f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;'>{corpo}</div>"


def _etapa_1() -> None:
    st.html(_cabecalho(1, "A pergunta", "Em quais quilômetros da via há mais chance de uma falha que pare trens nos "
                                        "próximos 3 meses?", 30)
            + "<p style='font-size:17px;line-height:1.5;max-width:760px;margin:0 0 16px;'>Todo mês, o modelo olha cada "
              "quilômetro da malha e dá uma nota de chance de falha. Os quilômetros com as maiores notas aparecem "
              "coloridos no unifilar, para a equipe inspecionar primeiro.</p>"
            + _cartoes([("1 km", "é o tamanho de cada trecho avaliado"), ("3 meses", "é o horizonte da previsão"),
                        ("todo mês", "a lista é refeita com os dados novos")], "#F5F6F8", 28))


def _etapa_2() -> None:
    st.html(_cabecalho(2, "O que ele olha", "Só o que já aconteceu antes do mês avaliado")
            + _cartoes([
                ("Histórico de falhas", "Quantas falhas o km teve e há quanto tempo. Também conta as falhas dos "
                                        "quilômetros vizinhos."),
                ("Defeitos da inspeção", "Quantos defeitos a ronda, o ultrassom, o carro de geometria e o drone "
                                         "registraram, de que tipo, com que prioridade e há quanto tempo estão abertos."),
                ("Contexto", "Se o km tem AMV e em que mês do ano estamos.")])
            + "<p style='font-size:15px;color:#3A4556;max-width:820px;margin:16px 0 0;'>O critério de priorização usado "
              "hoje não entra no modelo. Ele serve de régua: o modelo só vale a pena se apontar as falhas melhor do que "
              "ele.</p>")


def _etapa_3() -> None:
    bloco = lambda fundo, cor, a, b, raio: (
        f"<div style='background:{fundo};color:{cor};border-radius:{raio};padding:14px;'>"
        f"<div style='font-size:16px;font-weight:700;'>{a}</div><div style='font-size:14px;'>{b}</div></div>")
    st.html(_cabecalho(3, "Como ele aprende", "Estuda o passado e é cobrado num período que nunca viu")
            + "<div style='display:grid;grid-template-columns:22fr 8fr 19fr;gap:4px;margin-bottom:16px;'>"
            + bloco("#C9D3E3", COR_TITULO, "Estuda", "jan/2023 a out/2024", "10px 0 0 10px")
            + bloco("#2F4A75", "#FFFFFF", "Escolhe", "mai–out/2024", "0")
            + bloco("#E2B13C", COR_TITULO, "Prova", "jan/2025 a jul/2026", "0 10px 10px 0") + "</div>"
            + _cartoes([
                ("Estuda", "Vê, mês a mês, quais quilômetros falharam e o que eles tinham antes da falha."),
                ("Escolhe", "Testa algumas versões e fica com a melhor. A escolhida é uma Random Forest: centenas de "
                            "árvores de decisão que votam juntas."),
                ("Prova", "É cobrado em meses que nunca viu, como uma prova com gabarito guardado, corrigida uma vez "
                          "só.")]))


def _mes_curto(iso: str) -> str:
    t = pd.Timestamp(iso.strip())
    return f"{MESES_PT[t.month]}/{t.year}"


def _etapa_4() -> None:
    r = carregar_resultados_estudo()
    titulo = _cabecalho(4, "Ele acertou?", "Inspecionando os 10% de quilômetros indicados, quantas das falhas "
                                           "seguintes estavam lá?")
    if r is None:
        st.html(titulo)
        st.info("Tabelas do estudo não encontradas em Sentinel_ML\\outputs\\tabelas.")
        return
    barras = [("Modelo", r["modelo"], COR_TITULO, "#FFFFFF"),
              ("Regra &quot;quem falhou, falha de novo&quot;", r["regra_simples"], "#5B7DB1", "#FFFFFF"),
              ("Contagem de defeitos abertos", r["contagem"], "#8EA2C2", COR_TITULO),
              ("Critério de priorização atual", r["criterio_atual"], "#C8962E", COR_TITULO)]
    linhas = "".join(
        f"<div style='display:grid;grid-template-columns:260px minmax(0,1fr);gap:12px;align-items:center;'>"
        f"<span style='font-size:15px;font-weight:600;'>{nome}</span>"
        f"<div style='background:#F1F3F6;border-radius:6px;height:34px;'>"
        f"<div style='height:34px;border-radius:6px;width:{v:.1f}%;background:{cor};display:flex;align-items:center;"
        f"justify-content:flex-end;padding-right:10px;box-sizing:border-box;'>"
        f"<span style='font-size:15px;font-weight:700;color:{txt};'>{f'{v:.1f}'.replace('.', ',')}%</span></div></div></div>"
        for nome, v, cor, txt in barras)
    ini, fim = r["teste"].split(" a ")
    st.html(titulo + f"<div style='display:flex;flex-direction:column;gap:12px;max-width:900px;'>{linhas}</div>"
            f"<div style='background:#FBF5E6;border-radius:12px;padding:16px 18px;font-size:16px;line-height:1.5;"
            f"max-width:900px;margin-top:16px;'>{frase_resultado(r)}</div>"
            f"<p style='font-size:13px;color:#5B6577;margin:12px 0 0;'>Resultados do estudo no período de prova "
            f"({_mes_curto(ini)} a {_mes_curto(fim)}).</p>")


def _exemplos(df_risco: pd.DataFrame, ramais: list[str]) -> dict:
    """O trecho mais urgente de cada faixa, na gerência; se ela não tiver, na malha."""
    saida = {}
    for faixa in FAIXAS[:3]:
        base = df_risco[df_risco["faixa"] == faixa]
        local = base[base["ramal"].isin(ramais)]
        d = (local if len(local) else base).sort_values("posicao")
        if len(d):
            t = d.iloc[0]
            saida[f"{nome_ramal(t['ramal'], 'completo')} · KM {t['km_ini']:.0f}–{t['km_fim']:.0f}"] = t
    return saida


def _etapa_5(df_risco: pd.DataFrame, pacote: dict, ramais: list[str], gerencia: str) -> None:
    st.html(_cabecalho(5, "Por que este trecho?", "O que mais influenciou a nota de cada trecho"))
    exemplos = _exemplos(df_risco, ramais)
    if not exemplos:
        st.info("Nenhum trecho nas faixas de risco.")
        return
    nome = st.radio("Exemplo", list(exemplos), horizontal=True, key=f"etapa5_{gerencia}", label_visibility="collapsed")
    t = exemplos[nome]
    rotulo, fundo, cor = ESTILO_NIVEL[t["faixa"]]
    fatores = _fatores(t, pacote)
    maior = max((abs(v) for _, v in fatores), default=1) or 1
    barra = lambda v, lado: (
        f"<div style='height:22px;width:{abs(v) / maior * 100:.0f}%;background:"
        f"{COR_AUMENTA if v > 0 else COR_DIMINUI};border-radius:{'0 4px 4px 0' if lado == 'd' else '4px 0 0 4px'};'></div>")
    linhas = "".join(
        f"<div style='display:grid;grid-template-columns:300px minmax(0,1fr) minmax(0,1fr);align-items:center;'>"
        f"<span style='font-size:15px;padding-right:12px;'>{txt}</span>"
        f"<div style='display:flex;justify-content:flex-end;border-right:2px solid {COR_TITULO};height:28px;"
        f"align-items:center;'>{barra(v, 'e') if v < 0 else ''}</div>"
        f"<div style='display:flex;height:28px;align-items:center;'>{barra(v, 'd') if v > 0 else ''}</div></div>"
        for txt, v in fatores)
    amostra = lambda c: f"<span style='width:16px;height:10px;background:{c};border-radius:3px;display:inline-block;margin-right:6px;'></span>"
    st.html(f"<div style='display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px;'>"
            f"<span style='font-size:12px;font-weight:700;border-radius:999px;padding:4px 10px;background:{fundo};"
            f"color:{cor};'>{rotulo}</span><span style='font-size:18px;font-weight:700;color:{COR_TITULO};'>{nome}</span></div>"
            f"<div style='display:flex;flex-direction:column;gap:10px;max-width:900px;'>{linhas}</div>"
            f"<div style='display:flex;gap:18px;font-size:14px;color:#3A4556;margin:14px 0;'>"
            f"<span>{amostra(COR_AUMENTA)}aumenta a chance</span><span>{amostra(COR_DIMINUI)}diminui a chance</span></div>"
            "<p style='font-size:15px;color:#3A4556;max-width:860px;margin:0;'>Esse &quot;porquê&quot; vem do SHAP, um método "
            "que mede quanto cada fator puxou a nota do trecho para cima ou para baixo. Aqui estão os 4 fatores da via "
            "que mais influenciaram a nota; o ramal e o mês do ano também entram na nota, mas ficam de fora porque não orientam a "
            "inspeção. É dele que sai a frase &quot;Por quê&quot; no unifilar.</p>")


def _etapa_6() -> None:
    st.html(_cabecalho(6, "O que ele não faz", "Limites que a equipe precisa conhecer")
            + _cartoes([
                ("Aponta o km, não o ativo", "Dentro do quilômetro, a ordem dos ativos segue os defeitos abertos e as "
                                             "falhas anteriores. Ela indica por onde começar, sem garantia de que aquele "
                                             "ativo é o que vai falhar."),
                ("Não diz qual falha vai acontecer", "Ele aponta a chance de alguma falha no km. O tipo e a causa das "
                                                     "falhas passadas aparecem no unifilar para a equipe julgar, mas "
                                                     "ainda não entram no modelo."),
                ("Não vê a inspeção sem achado", "O sistema só registra quando a inspeção encontra defeito. Trecho mais "
                                                 "inspecionado tende a ter mais defeitos registrados."),
                ("Depende do cadastro", "KM errado ou falha lançada com atraso pioram a previsão. Cadastro bem feito "
                                        "melhora o modelo todo mês.")])
            + f"<p style='font-size:16px;font-weight:600;color:{COR_TITULO};margin:16px 0 0;'>O modelo não substitui a "
              "decisão da equipe: ele mostra onde olhar primeiro.</p>")


def _ir_para(chave: str, etapa: int) -> None:
    st.session_state[chave] = etapa


@st.fragment
def _render_etapas(df_risco: pd.DataFrame, pacote: dict, ramais: list[str], gerencia: str) -> None:
    chave = f"etapa_modelo_{gerencia}"
    atual = st.session_state.setdefault(chave, 1)
    total = len(NOMES_ETAPAS)
    for i, (col, nome) in enumerate(zip(st.columns(total), NOMES_ETAPAS), start=1):
        col.button(f"{i} · {nome}", key=f"{chave}_nav{i}", use_container_width=True,
                   type="primary" if i == atual else "secondary", on_click=_ir_para, args=(chave, i))
    with st.container(border=True):
        if atual == 1:
            _etapa_1()
        elif atual == 2:
            _etapa_2()
        elif atual == 3:
            _etapa_3()
        elif atual == 4:
            _etapa_4()
        elif atual == 5:
            _etapa_5(df_risco, pacote, ramais, gerencia)
        else:
            _etapa_6()
        esq, _, dir_ = st.columns([1, 3, 1])
        esq.button("← Anterior", key=f"{chave}_ant", use_container_width=True, disabled=atual == 1,
                   on_click=_ir_para, args=(chave, atual - 1))
        dir_.button("Recomeçar" if atual == total else "Próximo →", key=f"{chave}_prox", type="primary",
                    use_container_width=True, on_click=_ir_para, args=(chave, 1 if atual == total else atual + 1))


@st.fragment
def _render_mais_fundo(df_risco: pd.DataFrame, df_ref: pd.DataFrame, pacote: dict, versao_modelo: float,
                       gerencia: str) -> None:
    caixa = st.expander("Para quem quiser ir mais fundo", key=f"mais_fundo_{gerencia}", on_change="rerun")
    if not caixa.open:          # fechado: nem carrega o modelo (quase 4 s na abertura da página)
        return
    with caixa:
        if not ECHARTS_OK:
            st.warning("streamlit-echarts não instalado.")
            return
        modelo_pac = None   # versão pública: o modelo treinado não é publicado
        ramal, trecho = _seletor_trecho(df_risco, df_ref, gerencia)
        if trecho is not None and modelo_pac is not None:
            st.markdown("##### 🎛️ Simulador \"E se…?\" — mexa e veja o modelo recalcular")
            _simulador(trecho, pacote, modelo_pac, df_risco, f"{gerencia}_{trecho['ramal']}_{int(trecho['seg'])}")
        if ramal:
            st.markdown("##### ⏪ Replay 2025–2026 — o modelo previu?")
            st.caption("Modelo do **estudo** (treinado só até out/2024): ele nunca viu estes meses. Em cada mês, o "
                       "ranking do início do mês × as falhas oficiais dos 90 dias seguintes.")
            _replay(pacote, ramal, f"{gerencia}_{ramal}")
# endregion


# region ====================== SESSÃO 8: Entrada pública ======================
def render_modelo_em_acao(df_risco: pd.DataFrame | None, df_ref: pd.DataFrame, gerencia: str) -> None:
    """
    Aba "🧠 Como o modelo funciona".

    Args:
        df_risco: ranking da malha (core.risco_ml.carregar_risco()[0]).
        df_ref:   notas da gerência (base inteira, sem filtros) — ramais e trecho de KM que ela cobre.
        gerencia: sigla (chaves dos widgets).
    """
    # Versão pública: sem o modelo treinado (.joblib não é publicado) → sem o simulador "E se…?"
    v_mod, v_pac = 0.0, _versao("modelo_em_acao.pkl")
    if df_risco is None or not v_pac:
        st.warning("🧠 Pacote do modelo não encontrado. No Sentinel_ML, rode `python -m src.pontuar` "
                   f"(gera `modelo_operacional.joblib` e `modelo_em_acao.pkl` em `{PASTA_APP_ML}`).")
        return
    pacote = _carregar_pacote(v_pac)
    _render_etapas(df_risco, pacote, sorted(df_ref["ramal"].dropna().unique()), gerencia)
    _render_mais_fundo(df_risco, df_ref, pacote, v_mod, gerencia)
# endregion
