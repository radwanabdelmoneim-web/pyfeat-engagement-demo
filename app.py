import streamlit as st
import cv2
import numpy as np
import pandas as pd
from feat import Detector
import time
from collections import deque
import plotly.express as px

st.set_page_config(page_title="Py-Feat Engagement Tracker", layout="wide")

st.title("🎯 Student Engagement & Emotion Tracker (Py-Feat)")
st.write("This app uses your webcam to estimate emotions and engagement (valence & arousal) in real time.")
st.write("✅ No video is stored. Please allow camera access when prompted.")

# --- Initialize detector ---
@st.cache_resource
def load_model():
    return Detector(
        face_model="retinaface",
        landmark_model="mobilefacenet",
        au_model="svm",
        emotion_model="resmasknet"
    )

detector = load_model()

# --- Interface controls ---
run = st.checkbox("▶️ Start Camera")
FRAME_WINDOW = st.image([])
placeholder_chart = st.empty()

# Data storage (limited window for smoother graph)
history = deque(maxlen=120)  # keep last 120 frames (~2 minutes)
camera = cv2.VideoCapture(0)

while run:
    ret, frame = camera.read()
    if not ret:
        st.warning("Camera not detected.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect_image(rgb_frame)

    if not result.empty:
        emotion = result.emotions.iloc[0].idxmax()
        valence = result.emotions["happy"].iloc[0] - result.emotions["sad"].iloc[0]
        arousal = float(result.emotions.sum(axis=1)) / len(result.emotions.columns)

        history.append({"time": time.time(), "valence": valence, "arousal": arousal, "emotion": emotion})

        cv2.putText(rgb_frame, f"Emotion: {emotion}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    else:
        cv2.putText(rgb_frame, "No face detected", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    FRAME_WINDOW.image(rgb_frame)

    # --- Update live chart ---
    if len(history) > 5:
        df = pd.DataFrame(history)
        fig = px.line(df,
