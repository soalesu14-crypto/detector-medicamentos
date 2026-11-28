"""app.py - Detector de empaques falsificados (demo académica, versión pública)"""
from pathlib import Path

import streamlit as st
from PIL import Image

from modelo import load_model, predict_image

MODEL_PATH = Path(__file__).parent / "modelo_falsificados.pt"

st.set_page_config(page_title="Detector de empaques falsificados", page_icon="💊")


@st.cache_resource
def get_model():
    return load_model(str(MODEL_PATH))


st.title("💊 Detector de empaques falsificados")
st.caption("Demo académica · Inteligencia Artificial Aplicada · Universidad de Lima")

st.warning(
    "**Esto es una demostración, no una herramienta de verificación.** El modelo se entrenó con un dataset "
    "**simulado** (imágenes dibujadas por código) y nunca vio medicamentos reales. **No lo uses para decidir "
    "si un medicamento es seguro.** Si sospechas de un medicamento falsificado, no lo consumas y consulta a un "
    "químico farmacéutico o a la autoridad sanitaria de tu país."
)

if not MODEL_PATH.exists():
    st.error("Falta el archivo del modelo (`modelo_falsificados.pt`).")
    st.stop()

model, ckpt = get_model()

archivo = st.file_uploader("Sube una foto del empaque (JPG, PNG o WEBP)", type=["jpg", "jpeg", "png", "webp"])

if archivo is not None:
    try:
        img = Image.open(archivo).convert("RGB")
    except Exception:
        st.error("No pude leer esa imagen. Prueba con otro archivo.")
        st.stop()

    st.image(img, caption="Imagen cargada", width=320)
    with st.spinner("Analizando..."):
        r = predict_image(img, model, ckpt)

    prob = r["prob_falsificado"]
    st.subheader("Resultado (solo demostrativo)")
    if r["falsificado"]:
        st.error("⚠️ **El modelo detecta señales de posible falsificación**")
    else:
        st.info("ℹ️ **El modelo no detecta señales de falsificación**. Esto NO garantiza que el medicamento sea auténtico.")

    c1, c2 = st.columns(2)
    c1.metric("Probabilidad de falsificado", f"{prob:.1%}")
    c2.metric("Umbral de decisión", f"{r['umbral']:.2f}")
    st.progress(min(max(prob, 0.0), 1.0))

    if 0.35 <= prob <= 0.65:
        st.warning("Resultado poco seguro (cercano al umbral).")

    st.caption("Esta app no guarda las imágenes que subes. Algunas alteraciones no se ven en todas las vistas del empaque (lote, sello, etc.).")

with st.expander("¿Cómo funciona?"):
    st.write(
        "La foto se redimensiona a 224×224 y pasa por una red neuronal (ResNet18) ajustada con imágenes "
        "simuladas de empaques originales y falsificados. La red devuelve una probabilidad; si supera el "
        "umbral, se marca como posible falsificado."
    )
