#python -m streamlit run app.py
import streamlit as st
import subprocess
import webbrowser
import time

def run_audio_emotion_detection():
    st.write("🎧 Starting Audio Emotion Detection (Flask app)...")

    # Run Flask in background (non-blocking)
    process = subprocess.Popen(["python", "audio_emotion_cnn/app.py"])

    st.success("Flask server started successfully!")
    time.sleep(2)

    # Auto open the Flask app in browser
    webbrowser.open("http://127.0.0.1:5000")

def run_video_emotion_detection():
    st.write("🎥 Running Video Emotion Detection...")
    subprocess.Popen(["python", "Face-Expression-Recognition-using-Deep-Learning-main/main.py"])

def run_audio_video_emotion_detection():
    st.write("🎧🎥 Running Audio + Video Emotion Detection...")
    subprocess.Popen(["python", "both_audio_face/main.py"])

# Streamlit UI
st.title("Emotion Detection System")

st.subheader("Choose a mode:")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Audio Emotion Detection"):
        run_audio_emotion_detection()

with col2:
    if st.button("Video Emotion Detection"):
        run_video_emotion_detection()

with col3:
    if st.button("Audio + Video Detection"):
        run_audio_video_emotion_detection()

