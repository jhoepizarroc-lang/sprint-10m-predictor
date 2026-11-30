# -*- coding: utf-8 -*-
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Predictor Sprint 10 m", layout="wide")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10,
    "axes.unicode_minus": False,
})

ETIQ_ES = {
    "Edad (años)": "Edad (años)",
    "Peso (kg)": "Peso (kg)",
    "Estatura (cm)": "Estatura (cm)",
    "Envergadura (cm)": "Envergadura (cm)",
    "Perímetro brazo flexionado (cm)": "Perímetro de brazo flexionado (cm)",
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
    "Pliegue pantorrilla medial (mm)": "Pliegue de pantorrilla medial (mm)",
    "% de grasa (Faulkner)": "% de grasa (Faulkner)",
    "Endomorfia": "Endomorfia",
    "Mesomorfia": "Mesomorfia",
    "Ectomorfia": "Ectomorfia",
    "Salto_Vertical_cm": "Salto vertical (cm)",
    "Años_Experiencia": "Años de experiencia",
    "Anios_Experiencia": "Años de experiencia",
    "Frecuencia_Entrenamiento(dias)": "Frecuencia de entrenamiento (días)",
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

st.title("Predictor de rendimiento en sprint de 10 m")
st.markdown(
    "Modelo **Stacking (RF + XGBoost + Ridge → Ridge)** entrenado con protocolo ISAK, "
    "composición corporal, somatotipo y salto vertical. **No se almacena ningún dato ingresado.**"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Datos básicos y salto")
    edad = st.number_input("Edad (años)", 18, 30, 22)
    peso = st.number_input("Peso (kg)", 40.0, 140.0, 70.0, step=0.1)
    estatura = st.number_input("Estatura (cm)", 145.0, 210.0, 175.0, step=0.1)
    envergadura = st.number_input("Envergadura (cm)", 145.0, 220.0, 178.0, step=0.1)
    salto = st.number_input("Salto vertical (cm)", 10.0, 90.0, 45.0, step=0.5)
    exp = st.number_input("Años de experiencia", 0.0, 20.0, 4.0, step=0.5)
    frec = st.number_input("Frecuencia de entrenamiento (días/sem)", 1, 7, 4)

with col2:
    st.subheader("Perímetros y diámetros (cm)")
    p_brazo = st.number_input("Perímetro brazo flexionado", 15.0, 50.0, 31.0, step=0.1)
    p_cintura = st.number_input("Perímetro cintura", 50.0, 130.0, 76.0, step=0.1)
    p_cadera = st.number_input("Perímetro cadera", 60.0, 140.0, 94.0, step=0.1)
    p_muslo = st.number_input("Perímetro muslo", 35.0, 80.0, 54.0, step=0.1)
    p_pantorrilla = st.number_input("Perímetro pantorrilla", 25.0, 55.0, 36.0, step=0.1)
    d_humero = st.number_input("Diámetro húmero", 4.0, 10.0, 6.8, step=0.1)
    d_femur = st.number_input("Diámetro fémur", 6.0, 13.0, 9.5, step=0.1)

with col3:
    st.subheader("Pliegues (mm) y somatotipo")
    pl_triceps = st.number_input("Pliegue tríceps", 2.0, 40.0, 9.0, step=0.5)
    pl_subesc = st.number_input("Pliegue subescapular", 3.0, 40.0, 10.0, step=0.5)
    pl_supra = st.number_input("Pliegue supraespinal", 2.0, 40.0, 8.0, step=0.5)
    pl_abd = st.number_input("Pliegue abdominal", 3.0, 50.0, 12.0, step=0.5)
    pl_pant = st.number_input("Pliegue pantorrilla medial", 2.0, 35.0, 7.0, step=0.5)
    grasa = st.number_input("% de grasa (Faulkner)", 3.0, 35.0, 11.5, step=0.1)
    endo = st.number_input("Endomorfia", 0.5, 10.0, 2.5, step=0.1)
    meso = st.number_input("Mesomorfia", 0.5, 10.0, 4.8, step=0.1)
    ecto = st.number_input("Ectomorfia", 0.5, 10.0, 2.6, step=0.1)

st.divider()

if st.button("Estimar tiempo en 10 m", type="primary", use_container_width=True):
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
        "IMC": peso / (estatura / 100) ** 2,
        "Indice_envergadura": envergadura / estatura,
        "Suma_4_pliegues": pl_triceps + pl_subesc + pl_supra + pl_abd,
    }

    df_caso = pd.DataFrame([datos])[columnas]
    prediccion = modelo.predict(df_caso)[0]

    res_col1, res_col2 = st.columns([1, 2])

    with res_col1:
        st.metric(
            label="Tiempo estimado en 10 m",
            value=f"{prediccion:.3f} s",
            help="Error típico de validación anidada (RMSE): ±0.0650 s",
        )
        st.info(
            "Nota metodológica: Este resultado es un valor de referencia orientado a "
            "identificar qué características morfológicas y físicas impulsan o frenan la "
            "aceleración (RMSE = 0.065 s)."
        )

    with res_col2:
        with st.spinner("Calculando contribución SHAP del deportista..."):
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

            orden = np.argsort(np.abs(sv))
            colores = ["#c1121f" if v > 0 else "#2a6f97" for v in sv[orden]]

            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            ax.barh([etiquetas[i] for i in orden], sv[orden], color=colores)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Valor SHAP (s) — Azul: reduce tiempo (más rápido) | Rojo: aumenta tiempo (más lento)")
            ax.set_title("Explicación local SHAP para el deportista evaluado")
            st.pyplot(fig)
