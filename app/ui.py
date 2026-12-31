import numpy as np
import pandas as pd
import io
import streamlit as st
import requests
import matplotlib.pyplot as plt
import librosa
import librosa.display

st.set_page_config(page_title="Indic Voice Sentiment AI", layout="wide")
st.title("🎙️Indic Voice Sentiment & Call-Routing AI")
st.markdown("Dual-Branch PyTorch Pipeline: **Custom CNN-BiLSTM-Attention (SER)** + **Faster-Whisper (ASR)**")


def plot_mel_spectrogram(audio_bytes):
    waveform, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    mel_spec = librosa.feature.melspectrogram(y=waveform, sr=sr, n_fft=1024, hop_length=512, n_mels=64)
    log_mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(log_mel_db, sr=sr, hop_length=512, x_axis="time", y_axis="mel", cmap="magma", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    plt.tight_layout()

    return fig


# allow user either to record live audio via microphone or upload an existing .wav file
audio_file = st.audio_input("Record your voice (Indian English)") or st.file_uploader("Or upload a .wav file", type=[".wav"])

if(audio_file is not None):
    # an interacrive audio player so the user can listen back to their recording/upload
    st.audio(audio_file)

    # create a primary action button to trigger the backend analysis
    if(st.button("Analyze Voice & Route Call", type="primary")):
        # show a loading spinner while FastAPI server runs faster-whisper and the custm PyTorch model
        with st.spinner("Running PyTorch Acoustic & Transcription Pipeline..."):
            response = requests.post(f"http://127.0.0.1:8000/analyze", files={"file": ("audio.wav", audio_file.getvalue(), "audio/wav")})
            if(response.status_code == 200):
                try:
                    data = response.json()
                except requests.exceptions.JSONDecodeError:
                    st.error("Server did not return Json:")
                    st.code(response.text[:500])
            else:
                st.error(f"Backend Error {response.status_code}")
                st.code(response.text[:500])

        #split the results area into two equal side-by-side columns
        col1, col2 = st.columns(2)

        # left col: display speech-to-text transcript and call-routing decision
        with col1:
            st.subheader("📝 Transcribed Speech (Faster-Whisper)")
            # show the transcribed English text inside an info box (or a fallback message if silent)
            st.info(data["transcript"] or "*[No Speech detected]*")

        

        # right col: display detetced emotion and probability distribution chart
        with col2:
            # show the top predicted emotion in uppercase alongside its percentage confidence score
            st.subheader(f"🎭 Detected Emotion: **{data['emotion'].upper()}** ({data['confidence']*100:.1f}%)")

            # convert the probabilities dictionary into a pandas DataFrame indexed by emotion name
            prob_df = pd.DataFrame.from_dict(data["probabilities"], orient="index", columns=["Probability"])

            # Render an interactive bar chart comparing the predicted probabilities across all 4 emotions
            st.bar_chart(prob_df)


        audio_bytes = audio_file.getvalue()
        st.subheader("Acoustic Feature View")
        spec_fig = plot_mel_spectrogram(audio_bytes)
        st.pyplot(spec_fig)
        plt.close(spec_fig) # Free memory after rendering