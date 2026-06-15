import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Klasifikasi Digit", page_icon=None, layout="centered")

@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)
    p = "outputs/mobilenetv2.pth"
    if not os.path.exists(p):
        st.error(f"File bobot {p} tidak ditemukan. Jalankan eksperimen dulu.")
        st.stop()
    model.load_state_dict(torch.load(p, map_location="cpu"))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_digit(img_pil):
    input_tensor = transform(img_pil).unsqueeze(0)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0].numpy()
    pred = int(np.argmax(probs))
    conf = float(probs[pred])
    top3 = [(int(i), float(probs[i])) for i in np.argsort(probs)[::-1][:3]]
    return pred, conf, top3

def show_top3(top3):
    for i, (label, prob) in enumerate(top3):
        color = "#1f77b4" if i == 0 else "#a0a0a0"
        pct = prob * 100
        st.markdown(
            f"<div style='display:flex;align-items:center;margin:3px 0'>"
            f"<span style='width:35px'>Digit {label}</span>"
            f"<div style='flex:1;height:18px;background:#eee;border-radius:4px'>"
            f"<div style='width:{pct:.0f}%;height:18px;background:{color};border-radius:4px;text-align:right;padding-right:4px;color:#fff;font-size:11px'>{pct:.0f}%</div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

st.title("Klasifikasi Digit Tulisan Tangan")
st.markdown("Prediksi digit **0-9** menggunakan **MobileNetV2** (akurasi 97%).")

f = st.file_uploader("Pilih file gambar digit", type=["jpg", "jpeg", "png"])
if f is not None:
    img = Image.open(f).convert("RGB")
    pred, conf, top3 = predict_digit(img)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(img, width=200)
    with c2:
        st.markdown(f"## **{pred}**")
        st.progress(conf, text=f"Keyakinan: {conf:.2%}")
        show_top3(top3)

st.markdown("---")
st.markdown("**MobileNetV2** — 5-Fold CV akurasi rata-rata **97.00%**.")
