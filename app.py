from pathlib import Path
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "face_mask_cnn.keras"

@st.cache_resource
def model_yukle():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

st.set_page_config(page_title="Maske Kontrolu", page_icon="😷")
st.title("Yuz Maskesi Tespiti")
st.write("Yuklenen veya kameradan cekilen goruntudeki yuzleri bulur ve hazir CNN modeline sorar.")
yuklenen = st.file_uploader("Gorsel yukle", type=["jpg", "jpeg", "png"])
kamera = st.camera_input("Ya da kamerayla cek")

if yuklenen or kamera:
    image = Image.open(yuklenen or kamera).convert("RGB")
    frame = np.array(image)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    yuzler = cv2.CascadeClassifier(cascade_path).detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(yuzler) == 0:
        st.warning("Yuz bulunamadi. Yuzu daha yakin ve aydinlik gosteren baska bir gorsel dene.")
    else:
        model = model_yukle()
        sonuc = image.copy()
        ciz = ImageDraw.Draw(sonuc)
        for x, y, w, h in yuzler:
            yuz = image.crop((x, y, x + w, y + h)).resize((100, 100))
            p = float(model.predict(np.asarray(yuz, dtype=np.float32)[None, ...] / 255.0, verbose=0)[0][0])
            etiket = "Maskesiz" if p >= 0.5 else "Maskeli"
            guven = p if p >= 0.5 else 1 - p
            renk = "red" if etiket == "Maskesiz" else "green"
            ciz.rectangle((x, y, x + w, y + h), outline=renk, width=4)
            ciz.text((x, max(0, y - 22)), f"{etiket} %{guven * 100:.0f}", fill=renk, stroke_width=2, stroke_fill="white")
        st.image(sonuc, caption=f"Bulunan yuz: {len(yuzler)}", use_container_width=True)

