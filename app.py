import os
import streamlit as st
from PIL import Image

from src.infer import CaptionPredictor

st.set_page_config(page_title="Image Captioning", layout="centered")
st.title("Image Captioning")
st.caption("ResNet-50 Encoder + LSTM Decoder (PyTorch)")

ckpt_path = os.path.join("checkpoints", "caption_model.pth")
vocab_path = os.path.join("checkpoints", "vocab.pkl")

if not (os.path.exists(ckpt_path) and os.path.exists(vocab_path)):
    st.warning("Model checkpoint ya vocab.pkl nahi mila. Pehle `python src/train.py` run karo.")
    st.stop()


@st.cache_resource
def load_predictor(ckpt: str, vocab: str) -> CaptionPredictor:
    return CaptionPredictor(checkpoint_path=ckpt, vocab_path=vocab)


predictor = load_predictor(ckpt_path, vocab_path)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    with st.spinner("Generating caption..."):
        caption = predictor.predict(image)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(image, caption="Input Image", use_container_width=True)
    with col2:
        st.markdown("### Generated Caption")
        st.write(caption if caption else "No caption generated.")