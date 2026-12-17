import json

import numpy as np
import requests
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = "paddy_model_v2.keras"
CLASSES_PATH = "class_names.json"
THRESHOLD = 0.80  # below this the app says "not sure"

# class name: (English name, Telugu name, Telugu advice)
INFO = {
    "bacterial_leaf_blight": ("Bacterial leaf blight", "బాక్టీరియా ఆకు ఎండు తెగులు",
        "యూరియా ఎక్కువగా వేయకండి. పొలంలో నిల్వ ఉన్న నీటిని తీసేయండి."),
    "bacterial_leaf_streak": ("Bacterial leaf streak", "బాక్టీరియా ఆకు చార తెగులు",
        "యూరియా తగ్గించండి. ఈ పొలం నీరు ఇతర పొలాల్లోకి పారకుండా చూడండి."),
    "bacterial_panicle_blight": ("Bacterial panicle blight", "బాక్టీరియా వెన్ను ఎండు తెగులు",
        "ఈ పొలం ధాన్యాన్ని విత్తనంగా వాడకండి."),
    "blast": ("Blast", "అగ్గి తెగులు",
        "యూరియా వేయడం తాత్కాలికంగా ఆపండి. గట్లపై కలుపు తీసేయండి."),
    "brown_spot": ("Brown spot", "గోధుమ రంగు మచ్చ తెగులు",
        "నేల పరీక్ష చేయించి పోషకాలు, ముఖ్యంగా పొటాష్, సరిగ్గా అందించండి. నీటి ఎద్దడి రాకుండా చూడండి."),
    "dead_heart": ("Dead heart (stem borer)", "కాండం తొలిచే పురుగు (మొవ్వు ఎండిపోవడం)",
        "పురుగు గుడ్ల సముదాయాలను, ఎండిన మొవ్వులను ఏరి నాశనం చేయండి."),
    "downy_mildew": ("Downy mildew", "బూజు తెగులు",
        "తెగులు సోకిన మొక్కలను తీసి నాశనం చేయండి. నీరు ఎక్కువ రోజులు నిలవకుండా చూడండి."),
    "hispa": ("Hispa", "హిస్పా (ముళ్ల పురుగు)",
        "పురుగు ఆశించిన ఆకు కొనలను తుంచి నాశనం చేయండి."),
    "normal": ("Healthy", "ఆరోగ్యంగా ఉంది",
        "తెగులు లక్షణాలు కనిపించలేదు. పొలాన్ని క్రమం తప్పకుండా గమనిస్తూ ఉండండి."),
    "tungro": ("Tungro", "టుంగ్రో వైరస్ తెగులు",
        "ఇది పచ్చ దీపపు పురుగుల ద్వారా వ్యాపిస్తుంది. సోకిన మొక్కలను తీసేయండి."),
}

OFFICER = "మందులు వాడే ముందు రైతు సేవా కేంద్రం లేదా వ్యవసాయ అధికారిని సంప్రదించండి."

PLACES = {
    "Rajamahendravaram": (17.00, 81.80),
    "Kakinada": (16.99, 82.25),
    "Eluru": (16.71, 81.10),
    "Guntur": (16.31, 80.44),
    "Nellore": (14.44, 79.99),
    "Srikakulam": (18.30, 83.90),
    "Warangal": (17.97, 79.59),
    "Nizamabad": (18.67, 78.09),
}


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASSES_PATH) as f:
        return model, json.load(f)


def predict(image):
    model, classes = load_model()
    x = tf.image.resize(np.array(image), (224, 224))  # same resize as training
    probs = model.predict(x[None, ...], verbose=0)[0]
    best = int(probs.argmax())
    return classes[best], float(probs[best])


@st.cache_data(ttl=3600)
def humid_hours_per_day(lat, lon):
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": lat, "longitude": lon, "forecast_days": 3,
                "hourly": "temperature_2m,relative_humidity_2m",
                "timezone": "auto"},
        timeout=10,
    )
    r.raise_for_status()
    hourly = r.json()["hourly"]
    hours = sum(
        1 for t, h in zip(hourly["temperature_2m"], hourly["relative_humidity_2m"])
        if t is not None and h is not None and 20 <= t <= 28 and h >= 90
    )
    return hours / 3


st.title("🌾 వరి ఆకు తెగులు గుర్తింపు")
st.caption("Paddy leaf disease detector")

use_camera = st.toggle("Use camera")
if use_camera:
    file = st.camera_input("Take a leaf photo")
else:
        file = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png", "webp"])

if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(image, width=300)
    label, confidence = predict(image)

    if confidence < THRESHOLD:
        st.warning("Not sure / ఖచ్చితంగా చెప్పలేము. ఆకు దగ్గరగా, స్పష్టంగా ఉన్న ఫోటో తీయండి.")
    else:
        english, telugu, advice = INFO.get(label, (label, label, ""))
        st.subheader(f"{telugu} ({english})")
        st.write(f"Confidence: {confidence:.0%}")
        st.info(advice if label == "normal" else f"{advice}\n\n{OFFICER}")

st.divider()
st.subheader("అగ్గి తెగులు వాతావరణ ప్రమాదం (Blast weather risk)")
place = st.selectbox("Location", list(PLACES))

try:
    hours = humid_hours_per_day(*PLACES[place])
    if hours >= 10:
        st.error("ఎక్కువ (High): పొలాన్ని ప్రతిరోజూ గమనించండి.")
    elif hours >= 5:
        st.warning("మధ్యస్థం (Moderate): పొలాన్ని తరచుగా గమనించండి.")
    else:
        st.success("తక్కువ (Low)")
    st.caption(f"About {hours:.0f} humid, mild hours per day in the next 3 days. "
               "A simple estimate, not an official forecast. Weather data: Open-Meteo.com")
except requests.RequestException:
    st.write("Weather data is not available now.")
