# 🐟 Predictor de Biomasa de Anchoveta

Aplicación web interactiva para predecir la biomasa relativa de anchoveta (*Engraulis ringens*) en el mar peruano, utilizando un modelo de Red Neuronal MLP entrenado con variables oceanográficas y ambientales.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

---

## 🚀 Demo en línea

Despliega la app en **Streamlit Community Cloud** en pocos pasos (ver sección de despliegue abajo).

---

## 🧠 Modelo

| Parámetro | Detalle |
|---|---|
| Arquitectura | MLP (Perceptrón Multicapa) |
| Capas | 14 → 128 → 64 → 32 → 1 |
| Activación | ReLU + BatchNorm1d |
| Framework | PyTorch |
| Variables de entrada | 14 variables oceanográficas |
| Salida | Índice de biomasa relativa (0–1) |

---

## 📥 Variables de entrada (14 features)

| Variable | Unidad | Rango |
|---|---|---|
| Temperatura superficial del mar | °C | 14–26 |
| Anomalía de temperatura | °C | -3 – 3 |
| Salinidad | PSU | 34–36 |
| Oxígeno disuelto | mL/L | 0.5–7 |
| Clorofila-a | mg/m³ | 0.1–20 |
| Velocidad del viento | m/s | 0–15 |
| Índice ENSO (ONI) | — | -2.5 – 2.5 |
| Profundidad termoclina | m | 10–80 |
| Productividad primaria | mgC/m²/día | 50–800 |
| Mes del año | — | 1–12 |
| Latitud | °S | 3–18 |
| Profundidad de muestreo | m | 0–200 |
| Índice Costero El Niño (ICEN) | — | -3 – 3 |
| Upwelling index | — | -50 – 150 |

---

## 🖥️ Funcionalidades

- **Predicción manual**: sliders interactivos para cada variable, resultado con gauge visual y clasificación (Alta / Media / Baja).
- **Predicción por lote**: sube un CSV con múltiples muestras y descarga los resultados.
- **Análisis de sensibilidad**: visualiza cómo cada variable afecta la predicción e importancia relativa de las variables.

---

## 📦 Instalación local

```bash
git clone https://github.com/TU_USUARIO/anchoveta-predictor.git
cd anchoveta-predictor
pip install -r requirements.txt
streamlit run app.py
```

---

## ☁️ Despliegue en Streamlit Community Cloud

1. Haz un fork o sube este repositorio a tu GitHub.
2. Ve a [share.streamlit.io](https://share.streamlit.io) e inicia sesión con GitHub.
3. Haz clic en **"New app"**.
4. Selecciona el repositorio, la rama (`main`) y el archivo principal (`app.py`).
5. Haz clic en **Deploy** — ¡listo!

> **Nota:** El archivo `anchoveta_mlp_model.pth` debe estar en la raíz del repositorio.

---

## 📁 Estructura del repositorio

```
anchoveta-predictor/
├── app.py                      # Aplicación Streamlit principal
├── anchoveta_mlp_model.pth     # Pesos del modelo MLP
├── requirements.txt            # Dependencias Python
└── README.md                   # Este archivo
```

---

## 📄 Licencia

MIT License — libre uso con atribución.
