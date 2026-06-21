import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO

# ── Configuración de la página ──────────────────────────────────────────────
st.set_page_config(
    page_title="Predictor de Anchoveta",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Arquitectura del modelo ──────────────────────────────────────────────────
class MLPAnchoveta(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(14, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


# ── Carga del modelo (cacheada) ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = MLPAnchoveta()
    state_dict = torch.load(
        "anchoveta_mlp_model.pth", map_location="cpu", weights_only=False
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


# ── Variables de entrada (14 features) ──────────────────────────────────────
FEATURES = {
    "Temperatura superficial del mar (°C)":     {"min": 14.0, "max": 26.0, "default": 18.5, "unit": "°C"},
    "Anomalía de temperatura (°C)":             {"min": -3.0, "max":  3.0, "default":  0.0, "unit": "°C"},
    "Salinidad (PSU)":                          {"min": 34.0, "max": 36.0, "default": 35.0, "unit": "PSU"},
    "Oxígeno disuelto (mL/L)":                  {"min":  0.5, "max":  7.0, "default":  4.5, "unit": "mL/L"},
    "Clorofila-a (mg/m³)":                      {"min":  0.1, "max": 20.0, "default":  3.0, "unit": "mg/m³"},
    "Velocidad del viento (m/s)":               {"min":  0.0, "max": 15.0, "default":  5.0, "unit": "m/s"},
    "Índice ENSO (ONI)":                        {"min": -2.5, "max":  2.5, "default":  0.0, "unit": ""},
    "Profundidad termoclina (m)":               {"min": 10.0, "max": 80.0, "default": 35.0, "unit": "m"},
    "Productividad primaria (mgC/m²/día)":      {"min": 50.0, "max": 800.0,"default":300.0, "unit": "mgC/m²/día"},
    "Mes del año":                              {"min":  1.0, "max": 12.0, "default":  6.0, "unit": ""},
    "Latitud (°S)":                             {"min":  3.0, "max": 18.0, "default": 10.0, "unit": "°S"},
    "Profundidad de muestreo (m)":              {"min":  0.0, "max": 200.0,"default": 50.0, "unit": "m"},
    "Índice Costero El Niño (ICEN)":            {"min": -3.0, "max":  3.0, "default":  0.0, "unit": ""},
    "Upwelling index":                          {"min": -50.0,"max":150.0, "default": 40.0, "unit": ""},
}

FEATURE_NAMES = list(FEATURES.keys())

# ── Estilos CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a6b3c 0%, #0d4a2a 100%);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 8px 0;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.85;
    }
    .info-box {
        background-color: #e8f5e9;
        border-left: 4px solid #2e7d32;
        border-radius: 4px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #1b5e20;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("## 🐟")
with col_title:
    st.title("Predictor de Biomasa de Anchoveta")
    st.caption("Modelo de Red Neuronal MLP · Mar Peruano")

st.divider()

# ── Sidebar: carga de modelo y modo ─────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/cf/Flag_of_Peru.svg/320px-Flag_of_Peru.svg.png", width=80)
    st.markdown("### ⚙️ Configuración")

    model_status = st.empty()
    try:
        model = load_model()
        model_status.success("✅ Modelo cargado correctamente")
    except Exception as e:
        model_status.error(f"❌ Error: {e}")
        st.stop()

    st.markdown("---")
    st.markdown("### 📌 Acerca del modelo")
    st.markdown("""
    **Arquitectura:** MLP (Perceptrón Multicapa)
    
    **Capas:** 14 → 128 → 64 → 32 → 1
    
    **Activación:** ReLU + BatchNorm
    
    **Variables de entrada:** 14 variables oceanográficas y ambientales
    
    **Salida:** Biomasa relativa de anchoveta
    """)

# ── Tabs principales ─────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎛️ Predicción Manual", "📂 Predicción por Lote (CSV)", "📊 Análisis de Sensibilidad"])

# ════════════════════════════════════════════════════════════════
# TAB 1 – Predicción manual
# ════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Ingresa los parámetros oceanográficos")
    st.markdown('<div class="info-box">Ajusta cada variable con los sliders y presiona <b>Predecir</b> para obtener el resultado.</div>', unsafe_allow_html=True)

    cols_per_row = 2
    feature_values = {}
    feature_list = list(FEATURES.items())

    for i in range(0, len(feature_list), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, (name, cfg) in enumerate(feature_list[i : i + cols_per_row]):
            with cols[j]:
                step = 0.1 if cfg["max"] - cfg["min"] <= 30 else 1.0
                val = st.slider(
                    label=name,
                    min_value=float(cfg["min"]),
                    max_value=float(cfg["max"]),
                    value=float(cfg["default"]),
                    step=step,
                    help=f"Unidad: {cfg['unit']}" if cfg["unit"] else None,
                )
                feature_values[name] = val

    st.markdown("---")
    predict_btn = st.button("🔮 Predecir Biomasa", type="primary", use_container_width=True)

    if predict_btn:
        input_tensor = torch.tensor(
            [[feature_values[n] for n in FEATURE_NAMES]], dtype=torch.float32
        )
        with torch.no_grad():
            prediction = model(input_tensor).item()

        # ── Resultado ──
        st.markdown("### Resultado de la predicción")
        c1, c2, c3 = st.columns(3)

        level = "🟢 Alta" if prediction > 25 else ("🟡 Media" if prediction > 12 else "🔴 Baja")
        confidence = min(100, max(0, abs(prediction - 23.5) / 23.5 * 100))

        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Biomasa Predicha</div>
                <div class="metric-value">{prediction:.2f}</div>
                <div class="metric-label">índice del modelo</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Nivel de abundancia</div>
                <div class="metric-value" style="font-size:1.6rem">{level}</div>
                <div class="metric-label">clasificación</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Confianza estimada</div>
                <div class="metric-value">{confidence:.1f}%</div>
                <div class="metric-label">alejamiento del umbral</div>
            </div>""", unsafe_allow_html=True)

        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prediction,
            number={"valueformat": ".2f"},
            delta={"reference": 23.5, "valueformat": ".2f"},
            gauge={
                "axis": {"range": [0, 50], "tickwidth": 1},
                "bar": {"color": "#1a6b3c"},
                "steps": [
                    {"range": [0, 12], "color": "#ffcdd2"},
                    {"range": [12, 25], "color": "#fff9c4"},
                    {"range": [25, 50], "color": "#c8e6c9"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": 23.5},
            },
            title={"text": "Índice de Biomasa de Anchoveta"},
        ))
        fig_gauge.update_layout(height=280, margin=dict(t=40, b=0))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Tabla de inputs
        with st.expander("📋 Ver parámetros utilizados"):
            df_inputs = pd.DataFrame(
                {"Variable": FEATURE_NAMES, "Valor": [feature_values[n] for n in FEATURE_NAMES],
                 "Unidad": [FEATURES[n]["unit"] for n in FEATURE_NAMES]}
            )
            st.dataframe(df_inputs, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════
# TAB 2 – Predicción por lote (CSV)
# ════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Carga un archivo CSV con múltiples muestras")

    # Plantilla descargable
    template_df = pd.DataFrame([{n: FEATURES[n]["default"] for n in FEATURE_NAMES}])
    csv_bytes = template_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar plantilla CSV",
        data=csv_bytes,
        file_name="plantilla_anchoveta.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Sube tu CSV aquí", type=["csv"])

    if uploaded:
        try:
            df_user = pd.read_csv(uploaded)
            st.write(f"**{len(df_user)} muestras detectadas**")

            # Verificar columnas
            missing = [c for c in FEATURE_NAMES if c not in df_user.columns]
            if missing:
                st.error(f"Columnas faltantes: {missing}")
            else:
                X = torch.tensor(df_user[FEATURE_NAMES].values, dtype=torch.float32)
                with torch.no_grad():
                    preds = model(X).squeeze().numpy()

                df_result = df_user.copy()
                df_result["Prediccion_Biomasa"] = preds
                df_result["Nivel"] = pd.cut(
                    preds,
                    bins=[-np.inf, 12, 25, np.inf],
                    labels=["Baja", "Media", "Alta"],
                )

                st.success("✅ Predicciones generadas")
                st.dataframe(df_result, use_container_width=True)

                # Histograma
                fig_hist = px.histogram(
                    df_result, x="Prediccion_Biomasa", color="Nivel",
                    nbins=30, title="Distribución de predicciones",
                    color_discrete_map={"Baja": "#ef5350", "Media": "#ffca28", "Alta": "#66bb6a"},
                )
                st.plotly_chart(fig_hist, use_container_width=True)

                # Descargar resultados
                out_csv = df_result.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Descargar resultados CSV", out_csv,
                                   "resultados_anchoveta.csv", "text/csv")

        except Exception as e:
            st.error(f"Error procesando el archivo: {e}")

# ════════════════════════════════════════════════════════════════
# TAB 3 – Análisis de sensibilidad
# ════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("¿Cuánto influye cada variable en la predicción?")
    st.markdown("Selecciona una variable y observa cómo varía la predicción al cambiarla, manteniendo las demás en sus valores por defecto.")

    sel_feature = st.selectbox("Variable a analizar:", FEATURE_NAMES)
    cfg = FEATURES[sel_feature]

    n_points = 50
    sweep = np.linspace(cfg["min"], cfg["max"], n_points)
    baseline = {n: FEATURES[n]["default"] for n in FEATURE_NAMES}

    results = []
    for val in sweep:
        row = baseline.copy()
        row[sel_feature] = val
        t = torch.tensor([[row[n] for n in FEATURE_NAMES]], dtype=torch.float32)
        with torch.no_grad():
            p = model(t).item()
        results.append(p)

    fig_sens = go.Figure()
    fig_sens.add_trace(go.Scatter(
        x=sweep, y=results, mode="lines+markers",
        line=dict(color="#1a6b3c", width=3),
        marker=dict(size=4),
        name="Biomasa predicha",
    ))
    fig_sens.add_hline(y=23.5, line_dash="dash", line_color="gray",
                       annotation_text="Media esperada (~23.5)")
    fig_sens.update_layout(
        title=f"Sensibilidad: {sel_feature}",
        xaxis_title=f"{sel_feature} ({cfg['unit']})" if cfg["unit"] else sel_feature,
        yaxis_title="Biomasa relativa predicha",
        height=400,
    )
    st.plotly_chart(fig_sens, use_container_width=True)

    # Importancia relativa (gradiente numérico simple)
    st.markdown("### 📊 Importancia relativa de todas las variables")
    importances = []
    for name in FEATURE_NAMES:
        lo_row = {n: FEATURES[n]["default"] for n in FEATURE_NAMES}
        hi_row = lo_row.copy()
        lo_row[name] = FEATURES[name]["min"]
        hi_row[name] = FEATURES[name]["max"]
        t_lo = torch.tensor([[lo_row[n] for n in FEATURE_NAMES]], dtype=torch.float32)
        t_hi = torch.tensor([[hi_row[n] for n in FEATURE_NAMES]], dtype=torch.float32)
        with torch.no_grad():
            imp = abs(model(t_hi).item() - model(t_lo).item())
        importances.append(imp)

    df_imp = pd.DataFrame({"Variable": FEATURE_NAMES, "Importancia": importances})
    df_imp = df_imp.sort_values("Importancia", ascending=True)

    fig_imp = px.bar(
        df_imp, x="Importancia", y="Variable", orientation="h",
        title="Rango de predicción al variar cada variable (min→max)",
        color="Importancia", color_continuous_scale="Greens",
    )
    fig_imp.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("🐟 Predictor de Anchoveta · Modelo MLP PyTorch · Desarrollado con Streamlit")
