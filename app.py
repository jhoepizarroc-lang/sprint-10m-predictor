# -*- coding: utf-8 -*-
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

st.set_page_config(
    page_title="Sprint 10m · Evaluación Antropométrica",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------
# Estilos: Minimalista, sobrio, oscuro mate con acentos en azul
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #f1f5f9 !important;
        }

        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0d1117 !important;
            color: #f1f5f9 !important;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        label, .stNumberInput label, .stSelectbox label, p, span, li {
            color: #cbd5e1 !important;
        }

        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background-color: #161b22 !important;
            border: 1px solid #30363d !important;
            color: #f8fafc !important;
            border-radius: 6px !important;
        }
        input {
            color: #f8fafc !important;
            -webkit-text-fill-color: #f8fafc !important;
            font-weight: 500 !important;
        }

        .app-header {
            border-bottom: 1px solid #21262d;
            padding-bottom: 0.9rem;
            margin-bottom: 1.25rem;
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .app-title {
            font-size: 1.4rem;
            font-weight: 700;
            color: #f8fafc !important;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .app-sub {
            font-size: 0.85rem;
            color: #8b949e !important;
            margin: 0;
        }

        .panel-box {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 1.25rem;
        }
        .panel-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #8b949e !important;
            margin-bottom: 0.5rem;
        }

        .time-display {
            font-size: 2.75rem;
            font-weight: 700;
            color: #f8fafc !important;
            letter-spacing: -0.03em;
            line-height: 1.05;
        }
        .time-unit {
            font-size: 1.1rem;
            font-weight: 500;
            color: #8b949e !important;
        }
        .time-range {
            font-size: 0.82rem;
            color: #58a6ff !important;
            margin-top: 0.35rem;
            font-weight: 500;
        }

        .mini-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.65rem;
            margin-top: 1rem;
            padding-top: 1rem;
            border-top: 1px solid #21262d;
        }
        .mini-item-label {
            font-size: 0.74rem;
            color: #8b949e !important;
        }
        .mini-item-val {
            font-size: 1rem;
            font-weight: 600;
            color: #f8fafc !important;
            margin-top: 0.1rem;
        }

        .summary-line {
            font-size: 0.84rem;
            color: #cbd5e1 !important;
            line-height: 1.5;
            margin-top: 0.85rem;
            padding-top: 0.85rem;
            border-top: 1px solid #21262d;
        }
        .summary-line strong {
            color: #f8fafc !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            background-color: #161b22;
            padding: 0.3rem;
            border-radius: 7px;
            border: 1px solid #30363d;
            gap: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 5px;
            padding: 0.45rem 0.8rem;
            font-weight: 500;
            font-size: 0.83rem;
            color: #8b949e !important;
            background-color: transparent !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1f6feb !important;
            color: #ffffff !important;
        }
        .stTabs [aria-selected="true"] p {
            color: #ffffff !important;
            font-weight: 600 !important;
        }

        div.stButton > button[kind="primary"] {
            background-color: #1f6feb !important;
            border: 1px solid #388bfd !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.6rem 1.25rem !important;
            border-radius: 6px !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #388bfd !important;
        }
        div.stButton > button[kind="primary"] p {
            color: #ffffff !important;
        }

        section[data-testid="stSidebar"] {
            background-color: #161b22 !important;
            border-right: 1px solid #30363d !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

ETIQ = {
    "Edad (años)": "Edad",
    "Peso (kg)": "Peso corporal",
    "Estatura (cm)": "Estatura",
    "Envergadura (cm)": "Envergadura",
    "Perímetro brazo flexionado (cm)": "Perímetro brazo flexionado",
    "Perímetro cintura (cm)": "Perímetro cintura",
    "Perímetro cadera (cm)": "Perímetro cadera",
    "Perímetro muslo (cm)": "Perímetro muslo",
    "Perímetro pantorrilla (cm)": "Perímetro pantorrilla",
    "Diámetro húmero (cm)": "Diámetro húmero",
    "Diámetro fémur (cm)": "Diámetro fémur",
    "Pliegue tríceps (mm)": "Pliegue tríceps",
    "Pliegue subescapular (mm)": "Pliegue subescapular",
    "Pliegue supraespinal (mm)": "Pliegue supraespinal",
    "Pliegue abdominal (mm)": "Pliegue abdominal",
    "Pliegue pantorrilla medial (mm)": "Pliegue pantorrilla medial",
    "% de grasa (Faulkner)": "% grasa (Faulkner)",
    "Endomorfia": "Endomorfia",
    "Mesomorfia": "Mesomorfia",
    "Ectomorfia": "Ectomorfia",
    "Salto_Vertical_cm": "Salto vertical",
    "Años_Experiencia": "Años de experiencia",
    "Anios_Experiencia": "Años de experiencia",
    "Frecuencia_Entrenamiento(dias)": "Frecuencia semanal",
    "IMC": "IMC",
    "Indice_envergadura": "Índice envergadura/estatura",
    "Suma_4_pliegues": "Suma de 4 pliegues",
}


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_stacking.joblib")


artefactos = cargar_modelo()
modelo = artefactos["modelo"]
columnas = artefactos["columnas"]
fondo_shap = artefactos["fondo_shap"]

# ------------------------------------------------------------------
# Barra lateral discreta para cargar casos de prueba
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("#### Perfiles de prueba")
    perfil = st.selectbox(
        "Cargar valores",
        [
            "Manual",
            "Velocista (salto alto)",
            "Promedio de referencia",
            "Adiposidad elevada",
        ],
    )
    st.caption("Los datos ingresados se procesan en memoria y no se almacenan.")

if perfil == "Velocista (salto alto)":
    defaults = dict(
        edad=23, peso=72.0, estatura=178.0, envergadura=183.0, salto=58.0, exp=6.0, frec=5,
        p_brazo=32.5, p_cintura=74.5, p_cadera=94.0, p_muslo=56.5, p_pant=37.5,
        d_humero=7.0, d_femur=9.8, pl_tri=6.5, pl_sub=8.0, pl_sup=6.0, pl_abd=8.5, pl_pan=5.0,
        grasa=9.4, endo=1.9, meso=5.3, ecto=2.7,
    )
elif perfil == "Adiposidad elevada":
    defaults = dict(
        edad=24, peso=81.0, estatura=174.0, envergadura=175.0, salto=36.0, exp=2.5, frec=3,
        p_brazo=33.0, p_cintura=86.0, p_cadera=99.0, p_muslo=57.0, p_pant=38.0,
        d_humero=6.9, d_femur=9.4, pl_tri=15.0, pl_sub=16.5, pl_sup=14.5, pl_abd=21.0, pl_pan=12.0,
        grasa=15.6, endo=4.3, meso=5.0, ecto=1.6,
    )
elif perfil == "Promedio de referencia":
    defaults = dict(
        edad=22, peso=70.5, estatura=174.5, envergadura=177.0, salto=44.5, exp=4.0, frec=4,
        p_brazo=31.0, p_cintura=77.5, p_cadera=94.5, p_muslo=54.0, p_pant=36.0,
        d_humero=6.8, d_femur=9.5, pl_tri=9.5, pl_sub=10.5, pl_sup=8.5, pl_abd=13.0, pl_pan=7.5,
        grasa=11.8, endo=2.7, meso=4.7, ecto=2.5,
    )
else:
    defaults = dict(
        edad=22, peso=70.0, estatura=175.0, envergadura=178.0, salto=45.0, exp=4.0, frec=4,
        p_brazo=31.0, p_cintura=76.0, p_cadera=94.0, p_muslo=54.0, p_pant=36.0,
        d_humero=6.8, d_femur=9.5, pl_tri=9.0, pl_sub=10.0, pl_sup=8.0, pl_abd=12.0, pl_pan=7.0,
        grasa=11.5, endo=2.5, meso=4.8, ecto=2.6,
    )

# ------------------------------------------------------------------
# Encabezado sobrio y directo
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1 class="app-title">Evaluación de Sprint en 10 m</h1>
        <p class="app-sub">Estimación del tiempo de aceleración a partir de antropometría y salto vertical</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Layout dividido en dos columnas: Izquierda = Entrada | Derecha = Resultados
# ------------------------------------------------------------------
col_izq, col_der = st.columns([1.15, 1.0], gap="large")

with col_izq:
    st.markdown('<div class="panel-label">Mediciones del deportista</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Generales y salto",
        "Perímetros y diámetros",
        "Pliegues (mm)",
        "Grasa y somatotipo",
    ])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            edad = st.number_input("Edad (años)", 18, 30, defaults["edad"])
            peso = st.number_input("Peso (kg)", 40.0, 140.0, defaults["peso"], step=0.1)
            estatura = st.number_input("Estatura (cm)", 145.0, 210.0, defaults["estatura"], step=0.1)
            envergadura = st.number_input("Envergadura (cm)", 145.0, 220.0, defaults["envergadura"], step=0.1)
        with c2:
            salto = st.number_input("Salto vertical (cm)", 10.0, 90.0, defaults["salto"], step=0.5)
            exp = st.number_input("Experiencia deportiva (años)", 0.0, 20.0, defaults["exp"], step=0.5)
            frec = st.number_input("Entrenamiento (días/semana)", 1, 7, defaults["frec"])

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            p_brazo = st.number_input("Brazo flexionado (cm)", 15.0, 50.0, defaults["p_brazo"], step=0.1)
            p_cintura = st.number_input("Cintura (cm)", 50.0, 130.0, defaults["p_cintura"], step=0.1)
            p_cadera = st.number_input("Cadera (cm)", 60.0, 140.0, defaults["p_cadera"], step=0.1)
            p_muslo = st.number_input("Muslo (cm)", 35.0, 80.0, defaults["p_muslo"], step=0.1)
        with c2:
            p_pantorrilla = st.number_input("Pantorrilla (cm)", 25.0, 55.0, defaults["p_pant"], step=0.1)
            d_humero = st.number_input("Diámetro húmero (cm)", 4.0, 10.0, defaults["d_humero"], step=0.1)
            d_femur = st.number_input("Diámetro fémur (cm)", 6.0, 13.0, defaults["d_femur"], step=0.1)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            pl_triceps = st.number_input("Tríceps (mm)", 2.0, 40.0, defaults["pl_tri"], step=0.5)
            pl_subesc = st.number_input("Subescapular (mm)", 3.0, 40.0, defaults["pl_sub"], step=0.5)
            pl_supra = st.number_input("Supraespinal (mm)", 2.0, 40.0, defaults["pl_sup"], step=0.5)
        with c2:
            pl_abd = st.number_input("Abdominal (mm)", 3.0, 50.0, defaults["pl_abd"], step=0.5)
            pl_pant = st.number_input("Pantorrilla medial (mm)", 2.0, 35.0, defaults["pl_pan"], step=0.5)

    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            grasa = st.number_input("% grasa corporal (Faulkner)", 3.0, 35.0, defaults["grasa"], step=0.1)
            endo = st.number_input("Endomorfia", 0.5, 10.0, defaults["endo"], step=0.1)
        with c2:
            meso = st.number_input("Mesomorfia", 0.5, 10.0, defaults["meso"], step=0.1)
            ecto = st.number_input("Ectomorfia", 0.5, 10.0, defaults["ecto"], step=0.1)

    imc_val = peso / (estatura / 100) ** 2
    ind_env_val = envergadura / estatura
    suma_4_val = pl_triceps + pl_subesc + pl_supra + pl_abd

    st.caption(
        f"Índices derivados: IMC **{imc_val:.1f} kg/m²** · "
        f"Envergadura/Estatura **{ind_env_val:.3f}** · "
        f"Suma 4 pliegues **{suma_4_val:.1f} mm**"
    )

    st.button("Calcular tiempo en 10 m", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Cálculo automático en la columna derecha (sin tener que bajar)
# ------------------------------------------------------------------
col_exp = "Anios_Experiencia" if "Anios_Experiencia" in columnas else "Años_Experiencia"

datos = {
    "Edad (años)": edad,
    "Peso (kg)": peso,
    "Estatura (cm)": estatura,
    "Envergadura (cm)": envergadura,
    "Perímetro brazo flexionado (cm)": p_brazo,
    "Perímetro cintura (cm)": p_cintura,
    "Perímetro cadera (cm)": p_cadera,
    "Perímetro muslo (cm)": p_muslo,
    "Perímetro pantorrilla (cm)": p_pantorrilla,
    "Diámetro húmero (cm)": d_humero,
    "Diámetro fémur (cm)": d_femur,
    "Pliegue tríceps (mm)": pl_triceps,
    "Pliegue subescapular (mm)": pl_subesc,
    "Pliegue supraespinal (mm)": pl_supra,
    "Pliegue abdominal (mm)": pl_abd,
    "Pliegue pantorrilla medial (mm)": pl_pant,
    "% de grasa (Faulkner)": grasa,
    "Endomorfia": endo,
    "Mesomorfia": meso,
    "Ectomorfia": ecto,
    "Salto_Vertical_cm": salto,
    col_exp: exp,
    "Frecuencia_Entrenamiento(dias)": frec,
    "IMC": imc_val,
    "Indice_envergadura": ind_env_val,
    "Suma_4_pliegues": suma_4_val,
}

df_caso = pd.DataFrame([datos])[columnas]
prediccion = modelo.predict(df_caso)[0]
vel_media = 10.0 / prediccion
rango_min = prediccion - 0.0650
rango_max = prediccion + 0.0650

idx = np.where(modelo.named_steps["sel"].get_support())[0]
base = modelo.named_steps["imp"].statistics_.astype(float)


def f_pred(m):
    m = np.atleast_2d(m)
    Z = np.tile(base, (len(m), 1))
    Z[:, idx] = m
    return modelo.predict(pd.DataFrame(Z, columns=columnas))


explainer = shap.KernelExplainer(f_pred, fondo_shap.iloc[:, idx].values)
sv = explainer.shap_values(df_caso.iloc[:, idx].values, silent=True)[0]
nombres_var = [ETIQ.get(columnas[i], columnas[i]) for i in idx]

idx_mejor = int(np.argmin(sv))
idx_peor = int(np.argmax(sv))

with col_der:
    st.markdown('<div class="panel-label">Resultado y desglose por variable</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="panel-box">
            <div class="time-display">{prediccion:.3f} <span class="time-unit">s</span></div>
            <div class="time-range">Rango estimado (±RMSE): {rango_min:.3f} s – {rango_max:.3f} s</div>
            <div class="mini-grid">
                <div>
                    <div class="mini-item-label">Velocidad media</div>
                    <div class="mini-item-val">{vel_media:.2f} m/s</div>
                </div>
                <div>
                    <div class="mini-item-label">Salto vertical</div>
                    <div class="mini-item-val">{salto:.1f} cm</div>
                </div>
                <div>
                    <div class="mini-item-label">Somatotipo</div>
                    <div class="mini-item-val">{endo:.1f} - {meso:.1f} - {ecto:.1f}</div>
                </div>
            </div>
            <div class="summary-line">
                <strong>Mayor aporte favorable:</strong> {nombres_var[idx_mejor]} ({sv[idx_mejor]:+.4f} s)<br>
                <strong>Mayor penalización:</strong> {nombres_var[idx_peor]} ({sv[idx_peor]:+.4f} s)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Gráfico interactivo real con Plotly (vectorial HTML/SVG)
    orden = np.argsort(np.abs(sv))
    sv_ord = sv[orden]
    etq_ord = [nombres_var[i] for i in orden]
    valores_reales = [df_caso.iloc[0, idx[i]] for i in orden]
    colores = ["#da3633" if v > 0 else "#388bfd" for v in sv_ord]
    efectos = ["Aumenta el tiempo (frena)" if v > 0 else "Reduce el tiempo (impulsa)" for v in sv_ord]

    margen = max(np.abs(sv_ord).max() * 0.30, 0.006)

    fig = go.Figure(
        go.Bar(
            x=sv_ord,
            y=etq_ord,
            orientation="h",
            marker=dict(color=colores, line=dict(width=0)),
            text=[f"{v:+.4f} s" for v in sv_ord],
            textposition="outside",
            textfont=dict(color="#f1f5f9", size=11, family="Inter"),
            customdata=np.column_stack([valores_reales, efectos]),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Valor medido: %{customdata[0]:.2f}<br>"
                "Impacto en sprint: <b>%{x:+.4f} s</b><br>"
                "%{customdata[1]}<extra></extra>"
            ),
        )
    )

    fig.add_vline(x=0, line_width=1.2, line_color="#484f58")

    fig.update_layout(
        height=390,
        margin=dict(l=10, r=20, t=12, b=38),
        paper_bgcolor="#161b22",
        plot_bgcolor="#0d1117",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=11.5),
        xaxis=dict(
            range=[sv_ord.min() - margen, sv_ord.max() + margen],
            title=dict(
                text="Efecto en el tiempo (s)  |  ← Reduce tiempo (Azul)  ·  Aumenta tiempo (Rojo) →",
                font=dict(size=11, color="#8b949e"),
            ),
            gridcolor="#21262d",
            zeroline=False,
            tickfont=dict(color="#cbd5e1", size=10.5),
        ),
        yaxis=dict(
            gridcolor="rgba(0,0,0,0)",
            tickfont=dict(color="#e2e8f0", size=11.5),
        ),
        showlegend=False,
        hoverlabel=dict(
            bgcolor="#161b22",
            bordercolor="#30363d",
            font=dict(color="#f8fafc", size=12, family="Inter"),
        ),
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
