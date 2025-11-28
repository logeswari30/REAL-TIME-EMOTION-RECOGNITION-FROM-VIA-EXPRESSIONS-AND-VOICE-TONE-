#python -m streamlit run app2.py 
import streamlit as st
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
import librosa
import tensorflow as tf

# ---------------------------
# Load Model
# ---------------------------
MODEL_PATH = r"C:\Users\DHARSHINI\Downloads\emotion\emotion\audio_emotion_cnn\model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Your model has 3 outputs
EMOTIONS = ["angry", "happy", "sad"]

st.title("🎤 Voice Emotion Detection App")
st.write("Record or upload audio to predict emotion.")

# ---------------------------
# 216-FEATURE EXTRACTION FUNCTION
# ---------------------------
def extract_216_features(path):
    y, sr = librosa.load(path, sr=16000)

    # Extract MFCC - 40 coefficients
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

    # Compute mean across time → shape (40,)
    mfcc_mean = np.mean(mfcc, axis=1)

    # Extract delta features (40)
    mfcc_delta = librosa.feature.delta(mfcc)
    delta_mean = np.mean(mfcc_delta, axis=1)

    # Extract delta-delta features (40)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    delta2_mean = np.mean(mfcc_delta2, axis=1)

    # Combine all → 40 + 40 + 40 = 120 features
    feature_vector = np.concatenate([mfcc_mean, delta_mean, delta2_mean], axis=0)

    # PAD to 216 if needed
    if len(feature_vector) < 216:
        pad_len = 216 - len(feature_vector)
        feature_vector = np.pad(feature_vector, (0, pad_len), mode='constant')
    else:
        feature_vector = feature_vector[:216]

    # Final shape (1, 216, 1)
    return feature_vector.reshape(1, 216, 1)


# ---------------------------
# PREDICTION FUNCTION
# ---------------------------
def get_emotion(audio_path):
    features = extract_216_features(audio_path)
    pred = model.predict(features)[0]
    emotion_index = np.argmax(pred)
    return EMOTIONS[emotion_index], pred


# ---------------------------
# RECORD AUDIO
# ---------------------------
st.subheader("🎙️ Record Audio")
duration = st.slider("Recording duration (seconds)", 2, 6, 3)

if st.button("Start Recording"):
    fs = 16000
    st.write("Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    audio_path = "recorded_voice.wav"
    write(audio_path, fs, audio)

    st.audio(audio_path)

    emotion, prob = get_emotion(audio_path)

    st.success(f"🎯 Detected Emotion: **{emotion.upper()}**")
    st.write("### Probabilities:")
    for i, e in enumerate(EMOTIONS):
        st.write(f"{e}: {prob[i]:.4f}")


# ---------------------------
# UPLOAD AUDIO
# ---------------------------
st.subheader("📤 Upload an Audio File")
uploaded = st.file_uploader("Upload a WAV file", type=["wav"])

if uploaded is not None:
    upload_path = "uploaded_audio.wav"
    with open(upload_path, "wb") as f:
        f.write(uploaded.read())

    st.audio(upload_path)

    emotion, prob = get_emotion(upload_path)

    st.success(f"🎯 Detected Emotion: **{emotion.upper()}**")
    st.write("### Probabilities:")
    for i, e in enumerate(EMOTIONS):
        st.write(f"{e}: {prob[i]:.4f}")
