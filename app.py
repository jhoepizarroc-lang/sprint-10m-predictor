# -*- coding: utf-8 -*-
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ------------------------------------------------------------------
# Configuración de página y estilos visuales
# ------------------------------------------------------------------
st.set_page_config(
    page_title="SprintLab 10m | Evaluación Predictiva",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* Tipografía y fondo limpio */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        /* Cabecera principal */
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.75rem;
            color: #f8fafc;
        }
        .hero-badge {
            display: inline-block;
            background-color: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.35);
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.4rem 0;
            color: #ffffff;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            color: #cbd5e1;
            margin: 0;
            line-height: 1.5;
        }

        /* Tarjetas de resultados */
        .kpi-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #0f766e;
            border-radius: 10px;
            padding: 1.4rem 1.5rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            margin-bottom: 1rem;
        }
        .kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 2.6rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.1;
        }
        .kpi-unit {
            font-size: 1.1rem;
            font-weight: 500;
            color: #475569;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #0f766e;
            font-weight: 500;
            margin-top: 0.5rem;
        }

        .derived-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.75rem;
            margin-top: 0.75rem;
        }
        .derived-item {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
        }
        .derived-item-label {
            font-size: 0.72rem;
            color: #64748b;
            font-weight: 500;
        }
        .derived-item-val {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1e293b;
            margin-top: 0.15rem;
        }

        /* Ajustes de pestañas y botones */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid #e2e8f0;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.65rem 1.1rem;
            font-weight: 600;
            font-size: 0.9rem;
        }
        div.stButton > button[kind="primary"] {
            background-color: #0f766e;
            border-color: #0f766e;
            font-weight: 600;
            padding: 0.65rem 1.25rem;
            border-radius: 8px;
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #115e59;
            border-color: #115e59;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.unicode_minus": False,
})

ETIQ_ES = {
    "Edad (años)": "Edad (años)",
    "Peso (kg)": "Peso corporal (kg)",
    "Estatura (cm)": "Estatura (cm)",
    "Envergadura (cm)": "Envergadura (cm)",
    "Perímetro brazo flexionado (cm)": "Perímetro brazo flexionado (cm)",
    "Perímetro cintura (cm)": "Perímetro de cintura (cm)",
    "Perímetro cadera (cm)": "Perímetro de cadera (cm)",
    "Perímetro muslo (cm)": "Perímetro de muslo (cm)",
    "Perímetro pantorrilla (cm)": "Perímetro de pantorrilla (cm)",
    "Diámetro húmero (cm)": "Diámetro del húmero (cm)",
    "Diámetro fémur (cm)": "Diámetro del fémur (cm)",
    "Pliegue tríceps (mm)": "Pliegue tríceps (mm)",
    "Pliegue subescapular (mm)": "Pliegue subescapular (mm)",
    "Pliegue supraespinal (mm)": "Pliegue supraespinal (mm)",
    "Pliegue abdominal (mm)": "Pliegue abdominal (mm)",
    "Pliegue pantorrilla medial (mm)": "Pliegue pantorrilla medial (mm)",
    "% de grasa (Faulkner)": "% de grasa (Faulkner)",
    "Endomorfia": "Endomorfia",
    "Mesomorfia": "Mesomorfia",
    "Ectomorfia": "Ectomorfia",
    "Salto_Vertical_cm": "Salto vertical (cm)",
    "Años_Experiencia": "Años de experiencia",
    "Anios_Experiencia": "Años de experiencia",
    "Frecuencia_Entrenamiento(dias)": "Frecuencia entrenamiento (días)",
    "IMC": "IMC (kg/m²)",
    "Indice_envergadura": "Índice envergadura/estatura",
    "Suma_4_pliegues": "Suma de 4 pliegues (mm)",
}


@st.cache_resource
def cargar_artefactos():
    return joblib.load("modelo_stacking.joblib")


artefactos = cargar_artefactos()
modelo = artefactos["modelo"]
columnas = artefactos["columnas"]
fondo_shap = artefactos["fondo_shap"]

# ------------------------------------------------------------------
# Barra lateral: Ficha técnica, perfiles de prueba y privacidad
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Ficha Metodológica")
    st.markdown(
        """
        **Arquitectura:** Stacking Regressor  
        - **Nivel 1:** Random Forest, XGBoost y Ridge  
        - **Metamodelo:** Ridge Regression  
        - **Validación:** Anidada 5×3 (3 repeticiones)  
        """
    )

    st.markdown("---")
    st.markdown("### Desempeño de Referencia")
    m1, m2 = st.columns(2)
    m1.metric("RMSE", "0.0650 s")
    m2.metric("R²", "0.5204")
    st.caption("Muestra: 56 deportistas varones (18–30 años) evaluados bajo protocolo ISAK.")

    st.markdown("---")
    st.markdown("### Perfiles de Ejemplo")
    perfil = st.selectbox(
        "Cargar valores de referencia",
        ["Personalizado", "Perfil Explosivo (Alto salto)", "Perfil Promedio Muestra"],
        help="Permite probar la aplicación rápidamente con valores típicos.",
    )

    st.markdown("---")
    st.markdown("### Privacidad y Uso")
    st.caption(
        "Los datos ingresados se procesan únicamente en memoria para el cálculo actual "
        "y no se almacenan en ninguna base de datos."
    )

# Valores predefinidos según selección en barra lateral
if perfil == "Perfil Explosivo (Alto salto)":
    defaults = dict(
        edad=23, peso=72.0, estatura=178.0, envergadura=182.0, salto=58.0, exp=6.0, frec=5,
        p_brazo=32.5, p_cintura=75.0, p_cadera=94.0, p_muslo=56.0, p_pant=37.0,
        d_humero=7.0, d_femur=9.8, pl_tri=7.0, pl_sub=8.5, pl_sup=6.5, pl_abd=9.0, pl_pan=5.5,
        grasa=9.8, endo=2.0, meso=5.2, ecto=2.7,
    )
elif perfil == "Perfil Promedio Muestra":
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
# Cabecera Hero
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">Protocolo ISAK · Machine Learning Explicable (SHAP)</div>
        <h1 class="hero-title">Evaluación Predictiva de Aceleración en Sprint de 10 m</h1>
        <p class="hero-subtitle">
            Estimación del tiempo de carrera a partir de antropometría, composición corporal, somatotipo
            y potencia explosiva de miembros inferiores, con desglose individual de impacto por variable.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Formulario organizado por pestañas clínicas/antropométricas
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Perfil General y Salto",
    "2. Perímetros y Diámetros Óseos",
    "3. Pliegues Cutáneos",
    "4. Composición y Somatotipo",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        edad = st.number_input("Edad (años)", 18, 30, defaults["edad"])
        exp = st.number_input("Experiencia deportiva (años)", 0.0, 20.0, defaults["exp"], step=0.5)
    with c2:
        peso = st.number_input("Peso corporal (kg)", 40.0, 140.0, defaults["peso"], step=0.1)
        frec = st.number_input("Frecuencia semanal (días)", 1, 7, defaults["frec"])
    with c3:
        estatura = st.number_input("Estatura (cm)", 145.0, 210.0, defaults["estatura"], step=0.1)
        envergadura = st.number_input("Envergadura (cm)", 145.0, 220.0, defaults["envergadura"], step=0.1)
    with c4:
        salto = st.number_input(
            "Salto vertical (cm)", 10.0, 90.0, defaults["salto"], step=0.5,
            help="Predictor principal del modelo (~51 % de importancia relativa).",
        )

with tab2:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        p_brazo = st.number_input("Perímetro brazo flexionado (cm)", 15.0, 50.0, defaults["p_brazo"], step=0.1)
        p_cintura = st.number_input("Perímetro cintura (cm)", 50.0, 130.0, defaults["p_cintura"], step=0.1)
    with c2:
        p_cadera = st.number_input("Perímetro cadera (cm)", 60.0, 140.0, defaults["p_cadera"], step=0.1)
        p_muslo = st.number_input("Perímetro muslo (cm)", 35.0, 80.0, defaults["p_muslo"], step=0.1)
    with c3:
        p_pantorrilla = st.number_input("Perímetro pantorrilla (cm)", 25.0, 55.0, defaults["p_pant"], step=0.1)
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
        grasa = st.number_input("% de grasa (Faulkner)", 3.0, 35.0, defaults["grasa"], step=0.1)
    with c2:
        endo = st.number_input("Endomorfia", 0.5, 10.0, defaults["endo"], step=0.1)
    with c3:
        meso = st.number_input("Mesomorfia", 0.5, 10.0, defaults["meso"], step=0.1)
    with c4:
        ecto = st.number_input("Ectomorfia", 0.5, 10.0, defaults["ecto"], step=0.1)

# Cálculo en tiempo real de las 3 variables derivadas
imc_val = peso / (estatura / 100) ** 2
ind_env_val = envergadura / estatura
suma_4_val = pl_triceps + pl_subesc + pl_supra + pl_abd

st.markdown("<br>", unsafe_allow_html=True)
col_btn, col_info = st.columns([1, 2])
with col_btn:
    ejecutar = st.button("Calcular Predicción y Explicación SHAP", type="primary", use_container_width=True)
with col_info:
    st.caption(
        f"Índices calculados automáticamente: **IMC** = {imc_val:.2f} kg/m² · "
        f"**Índice envergadura/estatura** = {ind_env_val:.3f} · "
        f"**Suma 4 pliegues** = {suma_4_val:.1f} mm"
    )

# ------------------------------------------------------------------
# Panel de Resultados
# ------------------------------------------------------------------
if ejecutar:
    st.markdown("---")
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
    intervalo_inf = prediccion - 0.0650
    intervalo_sup = prediccion + 0.0650

    res_left, res_right = st.columns([1.05, 1.95], gap="large")

    with res_left:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Tiempo Estimado en 10 Metros</div>
                <div class="kpi-value">{prediccion:.3f} <span class="kpi-unit">s</span></div>
                <div class="kpi-sub">Rango típico (±RMSE): {intervalo_inf:.3f} s – {intervalo_sup:.3f} s</div>
                <div class="derived-grid">
                    <div class="derived-item">
                        <div class="derived-item-label">Velocidad media</div>
                        <div class="derived-item-val">{vel_media:.2f} m/s</div>
                    </div>
                    <div class="derived-item">
                        <div class="derived-item-label">IMC</div>
                        <div class="derived-item-val">{imc_val:.1f}</div>
                    </div>
                    <div class="derived-item">
                        <div class="derived-item-label">Suma 4 pliegues</div>
                        <div class="derived-item-val">{suma_4_val:.1f} mm</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Interpretación Práctica")
        st.caption(
            "Los valores **negativos (verde/azulado)** indican variables que favorecen un menor tiempo "
            "(mayor aceleración), mientras que los **positivos (rojo)** representan factores que suman "
            "milésimas al tiempo estimado. Dado el error típico del modelo (0.065 s), úsese como "
            "referencia diagnóstica de perfil morfológico-funcional."
        )

    with res_right:
        with st.spinner("Calculando explicación local mediante KernelSHAP..."):
            idx = np.where(modelo.named_steps["sel"].get_support())[0]
            base = modelo.named_steps["imp"].statistics_.astype(float)

            def f_pred(m):
                m = np.atleast_2d(m)
                Z = np.tile(base, (len(m), 1))
                Z[:, idx] = m
                return modelo.predict(pd.DataFrame(Z, columns=columnas))

            explainer = shap.KernelExplainer(f_pred, fondo_shap.iloc[:, idx].values)
            sv = explainer.shap_values(df_caso.iloc[:, idx].values, silent=True)[0]
            etiquetas = [ETIQ_ES.get(columnas[i], columnas[i]) for i in idx]

            # Ordenar de menor a mayor magnitud para que la más influyente quede arriba
            orden = np.argsort(np.abs(sv))
            sv_ord = sv[orden]
            etq_ord = [etiquetas[i] for i in orden]
            colores = ["#dc2626" if v > 0 else "#0f766e" for v in sv_ord]

            fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
            fig.patch.set_facecolor("white")
            ax.set_facecolor("#f8fafc")

            bars = ax.barh(etq_ord, sv_ord, color=colores, height=0.62, edgecolor="none", zorder=3)
            ax.axvline(0, color="#334155", linewidth=1.0, zorder=4)
            ax.grid(axis="x", linestyle="--", alpha=0.5, color="#cbd5e1", zorder=0)

            # Etiquetas numéricas junto a cada barra
            margen = max(np.abs(sv_ord).max() * 0.18, 0.005)
            ax.set_xlim(sv_ord.min() - margen, sv_ord.max() + margen)
            for bar, val in zip(bars, sv_ord):
                offset = margen * 0.12 if val >= 0 else -margen * 0.12
                ha = "left" if val >= 0 else "right"
                ax.text(
                    val + offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:+.4f} s",
                    va="center",
                    ha=ha,
                    fontsize=8,
                    color="#1e293b",
                    fontweight="medium",
                )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#cbd5e1")
            ax.spines["bottom"].set_color("#cbd5e1")
            ax.tick_params(axis="both", colors="#334155", labelsize=8.5)
            ax.set_xlabel(
                "Contribución SHAP al tiempo en 10 m (s)  [Verde: acelera / Rojo: frena]",
                fontsize=9,
                color="#334155",
                labelpad=8,
            )
            ax.set_title(
                "Desglose Individual de Variables Activas (SHAP)",
                fontsize=10.5,
                fontweight="bold",
                color="#0f172a",
                loc="left",
                pad=10,
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
