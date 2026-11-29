"""
Unifilar de risco de falha de via — versão pública da ferramenta do estudo.

É a mesma tela usada pelas equipes (unifilar com zoom da malha ao ativo e
"Como o modelo funciona"), com os dados reais do mês de referência MASCARADOS:
ramais R01..R27, pátios P001.., quilometragem deslocada por ramal, sem
coordenadas, sem textos livres das notas e sem o modelo treinado.
Os dados são gerados por codigo/src/mascarar_publico.py.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Unifilar de risco · IME 2026.2", page_icon="🛤️", layout="wide")

from components.modelo_em_acao import render_modelo_em_acao          # noqa: E402
from components.unifilar_zoom import render_unifilar_zoom           # noqa: E402
from core.risco_ml import (carregar_ativos, carregar_falhas_detalhe,  # noqa: E402
                           carregar_resultados_estudo, carregar_risco)

REPO = "https://github.com/jcopaz/ime-ia-transportes"
APRESENTACAO = "https://jcopaz.github.io/ime-ia-transportes/"
ESCOPO = "publico"          # chave dos widgets (na ferramenta original, a sigla da gerência)

st.markdown("""
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
.topo { background: linear-gradient(135deg, #0A1322 0%, #1e3a5f 100%); padding: 18px 24px;
        border-radius: 12px; margin-bottom: 14px; }
.topo .eyebrow { font-size: .74rem; letter-spacing: .16em; text-transform: uppercase; color: #E2B13C; }
.topo h1 { color: #fff; font-size: 1.6rem; margin: 4px 0 2px 0; }
.topo p { color: #cbd5e1; margin: 0; font-size: .9rem; }
.aviso { border: 1px dashed #E2B13C; border-radius: 10px; padding: .55rem .9rem; color: #475569;
         font-size: .88rem; margin-bottom: .8rem; background: rgba(226,177,60,.07); }
</style>
""", unsafe_allow_html=True)

df_risco, meta = carregar_risco()
mes = pd.Timestamp(meta.get("mes_referencia")).strftime("%m/%Y") if meta.get("mes_referencia") else "-"

st.markdown(f"""
<div class="topo">
  <div class="eyebrow">IME · Inteligência Artificial Aplicada aos Transportes · 2026.2</div>
  <h1>🛤️ Unifilar de risco de falha de via (90 dias)</h1>
  <p>Ferramenta do estudo: ranking mensal dos trechos de 1 km por risco de falha nos próximos 90 dias,
     com motivos e ação sugerida · mês de referência <b style="color:#E2B13C">{mes}</b></p>
</div>
<div class="aviso">🔒 <b>Dados reais mascarados.</b> Para preservar a ferrovia estudada, ramais (R01–R27),
pátios (P001…) e ativos foram renomeados, a quilometragem foi deslocada em cada ramal e coordenadas,
números e textos das notas foram retirados. O modelo treinado não é publicado.
<a href="{APRESENTACAO}" target="_blank">Apresentação</a> · <a href="{REPO}" target="_blank">artigo e código</a></div>
""", unsafe_allow_html=True)

if df_risco is None:
    st.error("Dados da demonstração não encontrados em app/dados.")
    st.stop()

df_ramais = df_risco[["ramal", "km_ini"]].rename(columns={"km_ini": "km_real"})   # define os ramais exibidos

aba_unif, aba_ml, aba_res = st.tabs(["🗺️ Unifilar", "🧠 Como o modelo funciona", "📊 Resultados do estudo"])

with aba_unif:
    @st.fragment
    def _unifilar():
        render_unifilar_zoom(df_risco, meta, carregar_ativos(), carregar_falhas_detalhe(), df_ramais, ESCOPO, {})
    _unifilar()

with aba_ml:
    render_modelo_em_acao(df_risco, df_ramais, ESCOPO)

with aba_res:
    r = carregar_resultados_estudo()
    t = pd.read_csv(Path(__file__).parent / "dados" / "tabelas" / "desempenho_modelos.csv", encoding="utf-8-sig")
    st.markdown("Captura das falhas dos 90 dias seguintes nos **10% de trechos de maior risco**, no período de "
                f"teste ({r['teste'] if r else '-'}), avaliado uma única vez. "
                "Números reais e agregados (sem identificar a ferrovia).")
    if r:
        c = st.columns(4)
        c[0].metric("Modelo completo", f"{r['modelo']:.1f}%".replace(".", ","))
        c[1].metric("Regra de histórico (H3)", f"{r['regra_simples']:.1f}%".replace(".", ","))
        c[2].metric("Contagem de anomalias", f"{r['contagem']:.1f}%".replace(".", ","))
        c[3].metric("Critério atual (aproximado)", f"{r['criterio_atual']:.1f}%".replace(".", ","))
    cols = {"Método": "Método", "Configuração": "Configuração", "Captura 90d top 10% teste (%)": "Captura 10% (%)",
            "IC95 cluster inf": "IC95 inf", "IC95 cluster sup": "IC95 sup", "PR-AUC": "PR-AUC", "ROC-AUC": "ROC-AUC"}
    t = t[[c for c in cols if c in t.columns]].rename(columns=cols)
    t["Método"] = t["Método"].replace({"Score Sentinel (aproximado)": "Critério atual (aproximado)"})
    st.dataframe(t, hide_index=True, width="stretch")
    st.caption("Análise adicional com a tonelagem bruta (exploratória): 57,2% [49,7; 64,0]. Detalhes no artigo.")

st.divider()
st.caption("Declaração de uso de IA: este trabalho foi preparado com o auxílio de IA — Claude (Anthropic) e "
           "Codex (OpenAI) — no código, nas figuras, no protótipo de interface e na revisão do texto. Todos os "
           "valores foram conferidos pelo autor; a responsabilidade pelo conteúdo é do autor. · "
           "Júlio César de Oliveira Paz · IME 2026.2")
