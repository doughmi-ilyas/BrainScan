import numpy as np
import streamlit as st
from PIL import Image

from src.gradcam import gradcam_heatmap, overlay_heatmap
from src.predict import MODEL_PATH, load_model, predict_array

st.set_page_config(page_title="BrainScan AI", page_icon="🧠")
st.title("BrainScan AI")
st.write("Classification simple d'une image IRM cérébrale par CNN.")
st.warning("Cet outil est un support expérimental et ne remplace pas l'avis d'un professionnel de santé.")

uploaded_file = st.file_uploader(
    "Choisir une image",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Image sélectionnée", use_container_width=True)

    if not MODEL_PATH.exists():
        st.error("Le modèle n'existe pas encore. Lancez d'abord : python -m src.step2.train_model")
    elif st.button("Analyser l'image"):
        rgb = np.array(image.convert("RGB"))
        predicted_class, confidence = predict_array(rgb)

        st.success(f"Classe prédite : {predicted_class}")
        st.metric("Confiance du modèle", f"{confidence:.2%}")
        st.info("La confiance est une estimation du modèle, pas une certitude médicale.")

        heatmap, _ = gradcam_heatmap(rgb, load_model())
        st.image(
            overlay_heatmap(rgb, heatmap),
            caption="Grad-CAM : zones qui ont le plus influencé la décision",
            use_container_width=True,
        )
