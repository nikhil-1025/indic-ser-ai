# 🎙️ Indic Voice Sentiment & Call-Routing AI

[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![Streamlit](https://shields.io)](https://streamlit.io)

An end-to-end **Multimodal Deep Learning Pipeline** designed to transcribe **Indian-accented English** speech, detect real-time vocal emotion using a **custom-built PyTorch neural network**, and automate priority call-center routing.

---

## 📌 Problem Statement
In Indian customer support operations, automated systems often fail due to strong regional accents and an inability to detect vocal frustration. Relying solely on text keywords misses urgent escalations when a customer sounds angry or distressed while using polite words. This system solves both problems simultaneously by combining **Speech-to-Text (ASR)** with **Speech Emotion Recognition (SER)**.

---

## 🏗️ System Architecture

The application processes raw `.wav` audio through a standardized preprocessing block and splits into two parallel inference branches:

```text
                [User Voice Input (.wav) - Indian Accent]
                                    │
                                    ▼
             [Standardization: 16kHz, Mono, 4.0s Window]
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼                                               ▼
[Branch A: Speech-to-Text (ASR)]             [Branch B: Custom Emotion Model (SER)]
 Model: Faster-Whisper (Small)                Input: 3-Channel Acoustic Tensor [3, 64, 126]
 Optimization: INT8 / FP16 Quantization              (Log-Mel + MFCC + Delta-MFCC)
 Output: Transcribed English Text             Model: Custom 2D-CNN + BiLSTM + Attention
                                              Output: Neutral | Happy | Sad | Angry
            │                                               │
            └───────────────────────┬───────────────────────┘
                                    ▼
                      [Smart Call-Routing Engine]
               (Fuses Text Intent + Vocal Emotion Score)
                                    │
                                    ▼
                  [FastAPI Backend ➔ Streamlit UI]
```

---

## ✨ Key Engineering Highlights
* **Custom PyTorch SER Architecture (Trained from Scratch):** Built a hybrid **3-Block 2D-CNN + 2-Layer Bidirectional LSTM + Temporal Self-Attention** network (`CustomSERModel`) rather than relying on heavy black-box transformers, achieving **< 50ms CPU inference latency**.
* **3-Channel Acoustic Feature Engineering:** Extracted stacked **Log-Mel Spectrogram**, **MFCC**, and **Delta-MFCC** representations in `torchaudio`, regularized on-the-fly with **SpecAugment** (Frequency & Time Masking).
* **Imbalance & Regularization Handling:** Mitigated cross-dataset class imbalance using inverse-frequency **Class-Weighted Cross-Entropy Loss** with **Label Smoothing (`0.1`)**, **Cosine Annealing LR**, and gradient clipping.
* **Production Client-Server Deployment:** Decoupled inference into an asynchronous **FastAPI** REST backend paired with an interactive **Streamlit** live-microphone dashboard.

---

## 📊 Model Performance (Speaker-Independent Validation)

Evaluated on completely unseen Indian speakers across 4 harmonized emotion classes (`Neutral`, `Happy`, `Sad`, `Angry`):

| Metric | Score |
| :--- | :--- |
| **Validation Macro F1-Score** | **`[93.04%]`** *(Update after running `evaluate.py`)* |
| **Validation Accuracy** | **`[93%]`** *(Update after running `evaluate.py`)* |
| **ASR Model** | `Faster-Whisper (small)` (`INT8` CPU / `FP16` GPU) |

### Confusion Matrix
![Confusion Matrix](checkpoints/confusion_matrix.png)

---

## 📂 Repository Structure

```text
IndicSER/
├── data/
│   ├── raw_kai/               # Raw KAI corpus & kai_metadata.csv
│   ├── kai_splits/            # Segmented KAI emotion clips
│   ├── mandeley_data/         # Mendeley Indian English emotion clips
│   ├── train_val_metadata/    # train_metadata.csv, val_metadata.csv, test_metadata.csv
│   └── metadata.csv           # Unified master dataset index
├── src/
│   ├── split_kai.py           # Splits multi-emotion KAI clips into individual emotions
│   ├── metadata_maker.py      # Harmonizes labels & merges KAI + Mendeley
│   ├── train_val_splits.py    # train_test_split (train, val, test)
│   ├── feature_extraction.py  # Torchaudio 3-channel acoustic feature extractor
│   ├── emotion_model.py       # Custom 2D-CNN + BiLSTM + Temporal Attention model
│   ├── train.py               # Training loop with Class Weights & F1 checkpointing
│   ├── evaluation.py          # Generates Classification Report & Confusion Matrix
│   ├── asr_engine.py          # Faster-Whisper Indian English transcription wrapper
│   └── router.py              # Multimodal business-logic call-routing engine
├── app/
│   ├── api.py                 # FastAPI asynchronous REST server
│   └── ui.py                  # Streamlit live web dashboard
├── checkpoints/
│   ├── best_ser.pth           # Saved PyTorch model weights
│   └── confusion_matrix.png   # Evaluation heatmap
└── requirements.txt
```

---

## 🚀 Quickstart & Local Setup
### **Option-A: using git clone**
```bash
git clone https://github.com/nikhil-1025/indic-ser-ai.git
cd indic-ser-ai
pip install -r requirements.txt
```
**Terminal-1: — Start FastAPI Server:**
```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```
**Terminal 2 — Launch Streamlit Dashboard:(in the location /indic-ser-ai/)**
```bash
streamlit run app/ui.py
```

### **Option-B: retrain the models in your own system**
#### 1. Install Dependencies
```bash
cd IndicSER
pip install -r requirements.txt
```

#### 2. Prepare Data & Train the Custom Model
Place the downloaded **KAI** and **Mendeley** datasets inside `data/raw_kai/` and `data/mandeley_data/`, then run:
```bash
python src/split_kai.py
python src/metadata_maker.py
python src/train_val_splits.py
python -m src/train.py
python -m src/evaluation.py
```

#### 3. Run the FastAPI Backend & Streamlit UI

Open two terminal windows from the project root:

**Terminal 1 — Start FastAPI Server:**
```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Launch Streamlit Dashboard:**
```bash
streamlit run app/ui.py
```
Open your browser at `http://localhost:8501` to record your voice or upload a `.wav` file.

---

## 🛠️ Tech Stack
* **Deep Learning & Audio:** PyTorch, Torchaudio, Librosa, SoundFile
* **Speech Recognition:** Faster-Whisper (CTranslate2)
* **Machine Learning & Metrics:** Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn
* **Backend & Frontend:** FastAPI, Uvicorn, Streamlit, Requests

---

## 🔮 Future Enhancements
* Expand custom SER training to regional Indian languages (**Hindi, Telugu, Tamil**) using IITKGP and EmoTa corpora.
* Containerize FastAPI + Streamlit with **Docker** for multi-worker cloud scaling.
