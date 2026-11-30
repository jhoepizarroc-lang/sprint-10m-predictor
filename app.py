# -*- coding: utf-8 -*-
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ------------------------------------------------------------------
# Configuración general de la plataforma
# ------------------------------------------------------------------
st.set_page_config(
    page_title="KinesioSprint 10m | Evaluación de Aceleración Deportiva",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Estilos visuales: Paleta oscura mate de alto contraste (Dark Slate + Verde Jade)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #f8fafc !important;
        }

        /* Fondo principal oscuro mate */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0b1120 !important;
            color: #f8fafc !important;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3.5rem;
            max-width: 1320px;
        }

        /* Etiquetas de inputs y textos nativos de Streamlit con máxima legibilidad */
        label, .stNumberInput label, .stSelectbox label, p, span, li {
            color: #e2e8f0 !important;
        }

        /* Inputs numéricos y selectboxes en modo oscuro limpio */
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background-color: #162032 !important;
            border: 1px solid #2d3d57 !important;
            color: #ffffff !important;
            border-radius: 8px !important;
        }
        input {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            font-weight: 600 !important;
        }

        /* Barra superior de navegación / marca */
        .topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 12px;
            padding: 0.9rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }
        .brand-mark {
            width: 36px;
            height: 36px;
            background-color: #0d9488;
            color: #ffffff !important;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1rem;
            letter-spacing: -0.04em;
        }
        .brand-name {
            font-weight: 800;
            font-size: 1.12rem;
            color: #ffffff !important;
            letter-spacing: -0.02em;
        }
        .brand-sub {
            font-size: 0.8rem;
            color: #94a3b8 !important;
            font-weight: 500;
        }
        .status-pill {
            background-color: #064e3b;
            color: #6ee7b7 !important;
            border: 1px solid #059669;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }

        /* Banner principal */
        .hero-panel {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-left: 5px solid #14b8a6;
            border-radius: 12px;
            padding: 1.85rem 2.2rem;
            margin-bottom: 1.75rem;
        }
        .hero-kicker {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #2dd4bf !important;
            margin-bottom: 0.45rem;
        }
        .hero-heading {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            margin: 0 0 0.5rem 0;
            line-height: 1.2;
            color: #ffffff !important;
        }
        .hero-desc {
            font-size: 0.96rem;
            color: #cbd5e1 !important;
            max-width: 840px;
            line-height: 1.55;
            margin: 0;
        }

        /* Títulos de sección */
        .section-header {
            margin-bottom: 0.9rem;
        }
        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #ffffff !important;
            margin: 0;
        }
        .section-caption {
            font-size: 0.86rem;
            color: #94a3b8 !important;
            margin-top: 0.15rem;
        }

        /* Tarjetas de indicadores en vivo */
        .live-strip {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
            margin: 1.15rem 0 1.4rem 0;
        }
        .live-card {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 10px;
            padding: 1rem 1.2rem;
        }
        .live-card-title {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8 !important;
        }
        .live-card-num {
            font-size: 1.4rem;
            font-weight: 800;
            color: #ffffff !important;
            margin-top: 0.25rem;
        }
        .live-card-note {
            font-size: 0.8rem;
            color: #2dd4bf !important;
            margin-top: 0.15rem;
            font-weight: 500;
        }

        /* Tarjeta principal de diagnóstico */
        .result-card {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-top: 5px solid #14b8a6;
            border-radius: 12px;
            padding: 1.65rem;
        }
        .result-tag {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #2dd4bf !important;
            margin-bottom: 0.4rem;
        }
        .result-big {
            font-size: 3.1rem;
            font-weight: 800;
            color: #ffffff !important;
            letter-spacing: -0.03em;
            line-height: 1.05;
        }
        .result-big span {
            font-size: 1.25rem;
            font-weight: 600;
            color: #94a3b8 !important;
        }
        .result-range {
            display: inline-block;
            margin-top: 0.7rem;
            background-color: #1e293b;
            color: #e2e8f0 !important;
            border: 1px solid #334155;
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.35rem 0.8rem;
            border-radius: 6px;
        }
        .result-divider {
            border-top: 1px solid #1f2937;
            margin: 1.2rem 0;
        }
        .result-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            margin-bottom: 0.6rem;
        }
        .result-row-label {
            color: #94a3b8 !important;
        }
        .result-row-val {
            font-weight: 700;
            color: #ffffff !important;
        }

        /* Tarjeta resumen interpretativo */
        .insight-box {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            margin-top: 1rem;
        }
        .insight-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #ffffff !important;
            margin-bottom: 0.55rem;
        }
        .insight-list {
            margin: 0;
            padding-left: 1.15rem;
            font-size: 0.88rem;
            color: #cbd5e1 !important;
            line-height: 1.65;
        }
        .insight-list strong {
            color: #ffffff !important;
        }

        /* Pestañas y botones */
        .stTabs [data-baseweb="tab-list"] {
            background-color: #111827;
            padding: 0.4rem;
            border-radius: 10px;
            border: 1px solid #1f2937;
            gap: 0.4rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            padding: 0.6rem 1.05rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: #94a3b8 !important;
            background-color: transparent !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #0d9488 !important;
            color: #ffffff !important;
        }
        .stTabs [aria-selected="true"] p {
            color: #ffffff !important;
        }

        div.stButton > button[kind="primary"] {
            background-color: #0d9488 !important;
            border: 1px solid #14b8a6 !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            font-size: 0.96rem !important;
            padding: 0.75rem 1.5rem !important;
            border-radius: 10px !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #0f766e !important;
        }
        div.stButton > button[kind="primary"] p {
            color: #ffffff !important;
        }

        /* Barra lateral oscura coherente */
        section[data-testid="stSidebar"] {
            background-color: #0f172a !important;
            border-right: 1px solid #1e293b !important;
        }
        section[data-testid="stSidebar"] h3 {
            color: #ffffff !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Plus Jakarta Sans", "Inter", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.unicode_minus": False,
})

ETIQ_CLINICA = {
    "Edad (años)": "Edad cronológica",
    "Peso (kg)": "Masa corporal total",
    "Estatura (cm)": "Estatura",
    "Envergadura (cm)": "Envergadura de brazos",
    "Perímetro brazo flexionado (cm)": "Perímetro de brazo flexionado",
    "Perímetro cintura (cm)": "Perímetro de cintura",
    "Perímetro cadera (cm)": "Perímetro de cadera",
    "Perímetro muslo (cm)": "Perímetro de muslo",
    "Perímetro pantorrilla (cm)": "Perímetro de pantorrilla",
    "Diámetro húmero (cm)": "Diámetro óseo del húmero",
    "Diámetro fémur (cm)": "Diámetro óseo del fémur",
    "Pliegue tríceps (mm)": "Pliegue cutáneo tríceps",
    "Pliegue subescapular (mm)": "Pliegue cutáneo subescapular",
    "Pliegue supraespinal (mm)": "Pliegue cutáneo supraespinal",
    "Pliegue abdominal (mm)": "Pliegue cutáneo abdominal",
    "Pliegue pantorrilla medial (mm)": "Pliegue pantorrilla medial",
    "% de grasa (Faulkner)": "Porcentaje de grasa (Faulkner)",
    "Endomorfia": "Componente endomórfico",
    "Mesomorfia": "Componente mesomórfico",
    "Ectomorfia": "Componente ectomórfico",
    "Salto_Vertical_cm": "Potencia de salto vertical",
    "Años_Experiencia": "Experiencia competitiva",
    "Anios_Experiencia": "Experiencia competitiva",
    "Frecuencia_Entrenamiento(dias)": "Frecuencia de entrenamiento",
    "IMC": "Índice de Masa Corporal (IMC)",
    "Indice_envergadura": "Relación envergadura / estatura",
    "Suma_4_pliegues": "Sumatoria de 4 pliegues",
}


@st.cache_resource
def cargar_motor_predictivo():
    return joblib.load("modelo_stacking.joblib")


artefactos = cargar_motor_predictivo()
modelo = artefactos["modelo"]
columnas = artefactos["columnas"]
fondo_shap = artefactos["fondo_shap"]

# ------------------------------------------------------------------
# Barra lateral: Controles rápidos y guía clínica
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Casos de Referencia")
    st.caption("Cargue un perfil tipo para explorar el funcionamiento sin digitar datos.")
    perfil = st.selectbox(
        "Seleccionar perfil del deportista",
        [
            "Evaluación personalizada",
            "Velocista / Potencia explosiva alta",
            "Deportista promedio de referencia",
            "Perfil con mayor adiposidad",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### Guía de Lectura")
    st.markdown(
        """
        - **Tiempo estimado (s):** Proyección de aceleración en los primeros 10 metros desde salida parada.
        - **Factores que impulsan (verde):** Características físicas que reducen el tiempo de carrera.
        - **Factores que frenan (rojo):** Medidas que añaden milésimas al tiempo estimado.
        """
    )

    st.markdown("---")
    st.markdown("### Respaldo y Privacidad")
    st.caption(
        "Calibrado bajo estándar antropométrico **ISAK** con validación cruzada anidada "
        "(precisión típica **±0.065 s**). Los datos ingresados se procesan en tiempo real y "
        "**nunca se guardan ni comparten**."
    )

if perfil == "Velocista / Potencia explosiva alta":
    defaults = dict(
        edad=23, peso=72.0, estatura=178.0, envergadura=183.0, salto=58.0, exp=6.0, frec=5,
        p_brazo=32.5, p_cintura=74.5, p_cadera=94.0, p_muslo=56.5, p_pant=37.5,
        d_humero=7.0, d_femur=9.8, pl_tri=6.5, pl_sub=8.0, pl_sup=6.0, pl_abd=8.5, pl_pan=5.0,
        grasa=9.4, endo=1.9, meso=5.3, ecto=2.7,
    )
elif perfil == "Perfil con mayor adiposidad":
    defaults = dict(
        edad=24, peso=81.0, estatura=174.0, envergadura=175.0, salto=36.0, exp=2.5, frec=3,
        p_brazo=33.0, p_cintura=86.0, p_cadera=99.0, p_muslo=57.0, p_pant=38.0,
        d_humero=6.9, d_femur=9.4, pl_tri=15.0, pl_sub=16.5, pl_sup=14.5, pl_abd=21.0, pl_pan=12.0,
        grasa=15.6, endo=4.3, meso=5.0, ecto=1.6,
    )
elif perfil == "Deportista promedio de referencia":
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
# Barra Superior de Marca
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
        <div class="brand-wrap">
            <div class="brand-mark">KS</div>
            <div>
                <div class="brand-name">KinesioSprint · Evaluación de Rendimiento</div>
                <div class="brand-sub">Unidad de Antropometría Aplicada y Biomecánica de Aceleración</div>
            </div>
        </div>
        <div class="status-pill">● Protocolo ISAK Activo · Sesión Privada</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Cabecera Hero
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-panel">
        <div class="hero-kicker">Diagnóstico Morfológico y Potencia Explosiva</div>
        <h1 class="hero-heading">Estimación de Aceleración en Sprint de 10 Metros</h1>
        <p class="hero-desc">
            Ingrese las mediciones antropométricas y el salto vertical del deportista para obtener su tiempo
            proyectado de aceleración inicial junto con un informe detallado de qué variables físicas
            impulsan o limitan su desempeño.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Sección 1: Ficha de Evaluación del Deportista
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="section-header">
        <div class="section-title">Ficha de Evaluación Antropométrica y Funcional</div>
        <div class="section-caption">Complete las cuatro secciones con las medidas tomadas durante la valoración física.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "① Datos Generales y Salto Vertical",
    "② Perímetros Musculares y Diámetros Óseos",
    "③ Pliegues Cutáneos (Adiposidad)",
    "④ Composición Corporal y Somatotipo",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        edad = st.number_input("Edad (años)", 18, 30, defaults["edad"], help="Rango de referencia del estudio: 18 a 30 años.")
        exp = st.number_input("Experiencia deportiva (años)", 0.0, 20.0, defaults["exp"], step=0.5)
    with c2:
        peso = st.number_input("Peso corporal (kg)", 40.0, 140.0, defaults["peso"], step=0.1)
        frec = st.number_input("Días de entrenamiento / semana", 1, 7, defaults["frec"])
    with c3:
        estatura = st.number_input("Estatura (cm)", 145.0, 210.0, defaults["estatura"], step=0.1)
        envergadura = st.number_input("Envergadura (cm)", 145.0, 220.0, defaults["envergadura"], step=0.1)
    with c4:
        salto = st.number_input(
            "Salto vertical (cm)", 10.0, 90.0, defaults["salto"], step=0.5,
            help="Indicador clave de potencia explosiva en miembros inferiores.",
        )

with tab2:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        p_brazo = st.number_input("Brazo flexionado (cm)", 15.0, 50.0, defaults["p_brazo"], step=0.1)
        p_cintura = st.number_input("Cintura mínima (cm)", 50.0, 130.0, defaults["p_cintura"], step=0.1)
    with c2:
        p_cadera = st.number_input("Cadera máxima (cm)", 60.0, 140.0, defaults["p_cadera"], step=0.1)
        p_muslo = st.number_input("Muslo medio (cm)", 35.0, 80.0, defaults["p_muslo"], step=0.1)
    with c3:
        p_pantorrilla = st.number_input("Pantorrilla máxima (cm)", 25.0, 55.0, defaults["p_pant"], step=0.1)
    with c4:
        d_humero = st.number_input("Diámetro del húmero (cm)", 4.0, 10.0, defaults["d_humero"], step=0.1)
        d_femur = st.number_input("Diámetro del fémur (cm)", 6.0, 13.0, defaults["d_femur"], step=0.1)

with tab3:
    c1, c2, c3 = st.columns(3)
    with c1:
        pl_triceps = st.number_input("Pliegue tríceps (mm)", 2.0, 40.0, defaults["pl_tri"], step=0.5)
        pl_subesc = st.number_input("Pliegue subescapular (mm)", 3.0, 40.0, defaults["pl_sub"], step=0.5)
    with c2:
        pl_supra = st.number_input("Pliegue supraespinal (mm)", 2.0, 40.0, defaults["pl_sup"], step=0.5)
        pl_abd = st.number_input("Pliegue abdominal (mm)", 3.0, 50.0, defaults["pl_abd"], step=0.5)
    with c3:
        pl_pant = st.number_input("Pliegue pantorrilla medial (mm)", 2.0, 35.0, defaults["pl_pan"], step=0.5)

with tab4:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        grasa = st.number_input("% de grasa corporal (Faulkner)", 3.0, 35.0, defaults["grasa"], step=0.1)
    with c2:
        endo = st.number_input("Endomorfia (adiposidad)", 0.5, 10.0, defaults["endo"], step=0.1)
    with c3:
        meso = st.number_input("Mesomorfia (muscularidad)", 0.5, 10.0, defaults["meso"], step=0.1)
    with c4:
        ecto = st.number_input("Ectomorfia (linealidad)", 0.5, 10.0, defaults["ecto"], step=0.1)

# Cálculo automático de índices derivados
imc_val = peso / (estatura / 100) ** 2
ind_env_val = envergadura / estatura
suma_4_val = pl_triceps + pl_subesc + pl_supra + pl_abd

clasif_imc = (
    "Bajo peso" if imc_val < 18.5
    else "Rango normal" if imc_val < 25.0
    else "Sobrepeso / Alta masa"
)

st.markdown(
    f"""
    <div class="live-strip">
        <div class="live-card">
            <div class="live-card-title">Índice de Masa Corporal (IMC)</div>
            <div class="live-card-num">{imc_val:.2f} kg/m²</div>
            <div class="live-card-note">{clasif_imc}</div>
        </div>
        <div class="live-card">
            <div class="live-card-title">Relación Envergadura / Estatura</div>
            <div class="live-card-num">{ind_env_val:.3f}</div>
            <div class="live-card-note">Proporción de palanca corporal</div>
        </div>
        <div class="live-card">
            <div class="live-card-title">Sumatoria de 4 Pliegues</div>
            <div class="live-card-num">{suma_4_val:.1f} mm</div>
            <div class="live-card-note">Tríceps + Subescapular + Supraespinal + Abdominal</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_cta, _ = st.columns([1.2, 2.8])
with col_cta:
    evaluar = st.button("Generar Informe de Rendimiento", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Sección 2: Informe de Resultados y Factores Determinantes
# ------------------------------------------------------------------
if evaluar:
    st.markdown("---")
    st.markdown(
        """
        <div class="section-header">
            <div class="section-title">Informe de Aceleración y Perfil Biomecánico</div>
            <div class="section-caption">Resultados estimados y peso específico de cada medida evaluada en este deportista.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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

    with st.spinner("Analizando perfil antropométrico y generando diagnóstico..."):
        idx = np.where(modelo.named_steps["sel"].get_support())[0]
        base = modelo.named_steps["imp"].statistics_.astype(float)

        def f_pred(m):
            m = np.atleast_2d(m)
            Z = np.tile(base, (len(m), 1))
            Z[:, idx] = m
            return modelo.predict(pd.DataFrame(Z, columns=columnas))

        explainer = shap.KernelExplainer(f_pred, fondo_shap.iloc[:, idx].values)
        sv = explainer.shap_values(df_caso.iloc[:, idx].values, silent=True)[0]
        nombres_clinicos = [ETIQ_CLINICA.get(columnas[i], columnas[i]) for i in idx]

        idx_mejor = int(np.argmin(sv))
        idx_peor = int(np.argmax(sv))
        factor_favor = nombres_clinicos[idx_mejor]
        val_favor = sv[idx_mejor]
        factor_contra = nombres_clinicos[idx_peor]
        val_contra = sv[idx_peor]

    col_res1, col_res2 = st.columns([1.05, 1.95], gap="large")

    with col_res1:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-tag">Tiempo Proyectado en 10 m</div>
                <div class="result-big">{prediccion:.3f} <span>seg</span></div>
                <div class="result-range">Intervalo esperado: {rango_min:.3f} s – {rango_max:.3f} s</div>
                <div class="result-divider"></div>
                <div class="result-row">
                    <span class="result-row-label">Velocidad promedio (0–10 m)</span>
                    <span class="result-row-val">{vel_media:.2f} m/s</span>
                </div>
                <div class="result-row">
                    <span class="result-row-label">Potencia de salto registrada</span>
                    <span class="result-row-val">{salto:.1f} cm</span>
                </div>
                <div class="result-row">
                    <span class="result-row-label">Grasa corporal estimada</span>
                    <span class="result-row-val">{grasa:.1f} %</span>
                </div>
                <div class="result-row" style="margin-bottom:0;">
                    <span class="result-row-label">Biotipo dominante</span>
                    <span class="result-row-val">{endo:.1f} - {meso:.1f} - {ecto:.1f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">Síntesis para el Evaluador</div>
                <ul class="insight-list">
                    <li><strong>Principal fortaleza:</strong> <em>{factor_favor}</em> ({val_favor:+.4f} s sobre el tiempo base).</li>
                    <li><strong>Principal área de mejora:</strong> <em>{factor_contra}</em> ({val_contra:+.4f} s sobre el tiempo base).</li>
                    <li><strong>Alcance clínico:</strong> Úsese como referencia orientativa para seguimiento del entrenamiento y control morfológico.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_res2:
        orden = np.argsort(np.abs(sv))
        sv_ord = sv[orden]
        etq_ord = [nombres_clinicos[i] for i in orden]
        colores = ["#ef4444" if v > 0 else "#14b8a6" for v in sv_ord]

        fig, ax = plt.subplots(figsize=(7.8, 4.7), dpi=160)
        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#162032")

        bars = ax.barh(etq_ord, sv_ord, color=colores, height=0.62, zorder=3)
        ax.axvline(0, color="#64748b", linewidth=1.1, zorder=4)
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#334155", zorder=0)

        margen = max(np.abs(sv_ord).max() * 0.24, 0.006)
        ax.set_xlim(sv_ord.min() - margen, sv_ord.max() + margen)

        for bar, val in zip(bars, sv_ord):
            offset = margen * 0.10 if val >= 0 else -margen * 0.10
            ha = "left" if val >= 0 else "right"
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.4f} s",
                va="center",
                ha=ha,
                fontsize=8.2,
                color="#f8fafc",
                fontweight="semibold",
            )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.tick_params(axis="both", colors="#e2e8f0", labelsize=8.8)
        ax.set_xlabel(
            "Impacto en el tiempo de sprint (segundos)   |   ← Acelera (Verde)   ·   Frena (Rojo) →",
            fontsize=9,
            color="#cbd5e1",
            labelpad=9,
        )
        ax.set_title(
            "Impacto Individual de Cada Medida en el Resultado",
            fontsize=11,
            fontweight="bold",
            color="#ffffff",
            loc="left",
            pad=12,
        )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
