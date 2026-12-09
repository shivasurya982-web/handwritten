# InkSight — Handwritten Digit & Text Recognition System

An end-to-end **Handwritten Text Recognition (HTR)** web application built with **Python, TensorFlow/Keras (CNN & CRNN + BiLSTM + CTC), OpenCV, Scikit-learn, Flask, React, Vite, and Tailwind CSS**.

Supports **5 recognition modes** via interactive drawing canvas or image upload:
1. **Single Digit (`0–9`)**
2. **Multi-Digit Numbers** (e.g. `123`, `4567`, `20261208`)
3. **English Alphabets (`A–Z`, `a–z`)**
4. **Handwritten Words** (e.g. `HELLO`, `STUDENT`)
5. **Sentences & Multi-Line Paragraphs** (preserving word order and line breaks)

---

## Architecture Diagram

```mermaid
flowchart TB
    User["User (Draw Canvas / Upload Image)"] --> UI["InkSight React UI (ModeSelector, DrawingCanvas, ImageUpload)"]
    UI -->|"POST /api/predict/digit"| API["Flask REST API (backend/app.py)"]
    UI -->|"POST /api/predict/number"| API
    UI -->|"POST /api/predict/character"| API
    UI -->|"POST /api/predict/text"| API

    API --> Pre["OpenCV Preprocessing (preprocessing/image_processing.py)"]
    Pre --> Seg["OpenCV Segmentation (preprocessing/segmentation.py)"]

    API --> M1["DigitRecognizer (Mode 1)"]
    Seg --> M2["NumberRecognizer (Mode 2)"]
    M2 --> M1
    API --> M3["CharacterRecognizer (Mode 3)"]
    Seg --> M45["TextRecognizer (Modes 4 & 5)"]

    M45 -->|"Primary (Linux / WSL2)"| CRNN["CRNN: CNN + BiLSTM + CTC"]
    M45 -->|"Local Windows Fallback"| EMNIST62["EMNIST 62-Class Character Fallback"]
```

---

## Models & Datasets

| Mode | Dataset | Primary DL Architecture | Local Windows Fallback |
| :--- | :--- | :--- | :--- |
| **Digit (`0–9`)** | MNIST (`60k` train / `10k` test) | Keras 4-Conv2D CNN (`training/train_digits.py`) | Scikit-learn MLP (`training/train_fallback.py`) |
| **Multi-Digit Number** | MNIST | OpenCV Segmentation + Digit Recognizer | OpenCV Segmentation + Digit Fallback |
| **Alphabet (`A–Z`, `a–z`)** | NIST EMNIST ByClass (`52` letter classes) | Keras CNN (`training/train_characters.py`) | Scikit-learn EMNIST MLP (`training/train_characters_fallback.py`) |
| **Word / Sentence / Paragraph** | IAM Words (`backend/dataset/iam/`) or EMNIST Word Corpus | Keras CRNN + BiLSTM + CTC (`training/train_text.py`) | OpenCV Line/Word/Char Segmentation + 62-Class EMNIST MLP |

### Genuine Observed Evaluation Results (on this Windows Host)

- **MNIST Digits (`10,000` test images — `fallback_mlp.pkl`)**:
  - Test Accuracy: **`97.90%`**
  - Test Loss (log loss): **`0.0967`**
- **EMNIST Letters `A–Z, a–z` (`114,096` balanced train / `58,405` test images — `character_fallback_mlp.pkl`, HOG + Pixels)**:
  - Test Accuracy: **`73.87%`** across 52 case-sensitive classes
  - Test Loss: **`0.5767`**
- **EMNIST Alphanumeric `0–9, A–Z, a–z` (`123,896` balanced train / `116,323` test images — `alphanum_fallback_mlp.pkl`, HOG + Pixels)**:
  - Test Accuracy: **`77.71%`** across 62 classes
  - Test Loss: **`0.5642`**

*(On Linux / WSL2 / Google Colab where TensorFlow native libraries are not blocked by Windows Application Control, run `training/train_digits.py`, `training/train_characters.py`, and `training/train_text.py` to generate and serve `digit_model.keras`, `character_model.keras`, and `crnn_text_model.keras` with genuine CNN/CRNN accuracy, loss, CER, and WER metrics.)*

---

## Project Structure

```text
handwritten-digit-recognizer/
├── backend/
│   ├── dataset/                    # Cached MNIST / EMNIST / IAM datasets
│   ├── models/                     # Trained models & genuine metrics JSONs
│   ├── preprocessing/
│   │   ├── image_processing.py     # OpenCV grayscale, denoise, Otsu/adaptive threshold, deskew, alignment
│   │   └── segmentation.py         # OpenCV line, word, and character segmentation
│   ├── recognition/
│   │   ├── digit_recognizer.py     # Mode 1
│   │   ├── number_recognizer.py    # Mode 2
│   │   ├── character_recognizer.py # Mode 3
│   │   ├── crnn.py                 # CRNN (CNN + BiLSTM + CTC)
│   │   ├── ctc_decoder.py          # CTC greedy/beam decoding + CER/WER
│   │   └── text_recognizer.py      # Modes 4 & 5
│   ├── training/
│   │   ├── train.py / train_digits.py
│   │   ├── train_characters.py / train_characters_fallback.py
│   │   ├── train_text.py
│   │   ├── train_fallback.py
│   │   ├── emnist_loader.py
│   │   ├── evaluate.py
│   │   └── visualize.py
│   ├── tests/
│   │   ├── test_api.py
│   │   ├── test_preprocessing.py
│   │   └── test_htr_modes.py
│   ├── app.py
│   ├── config.py
│   └── requirements.txt
├── frontend/
│   ├── public/logo.svg
│   ├── src/
│   │   ├── components/             # Navbar, ModeSelector, DrawingCanvas, ImageUpload, PredictionResult, ProbabilityChart
│   │   ├── pages/Recognizer.jsx
│   │   ├── services/predictionService.js
│   │   ├── __tests__/App.test.jsx
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   └── package.json
├── docs/
│   ├── architecture.md
│   └── model_explanation.md
├── start_app.bat
├── LICENSE
└── README.md
```

---

## Setup & Training Instructions

### 1. Backend Dependencies
```bash
cd handwritten-digit-recognizer/backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux/macOS:        source .venv/bin/activate && pip install -r requirements.txt
```

### 2. Dataset Setup & Training
- **MNIST & EMNIST**: Downloaded automatically by the training scripts.
- **IAM Handwriting Database (optional for Mode 4/5 CRNN)**: Place `words.txt` and `words/` inside `backend/dataset/iam/`. If absent, `train_text.py` automatically composes word sequences from genuine NIST EMNIST characters.

Run TensorFlow CNN / CRNN training (Linux / WSL2 / Colab):
```bash
python -m training.train_digits
python -m training.train_characters
python -m training.train_text
```

Or run the local Scikit-learn MNIST & EMNIST fallback trainers (Windows-compatible):
```bash
python -m training.train_fallback
python -m training.train_characters_fallback
```

### 3. Run the Application
- **One-click Windows launcher**: Double-click `start_app.bat`
- **Or two terminals**:
  - Terminal 1 (`backend/`): `.\.venv\Scripts\python.exe app.py`
  - Terminal 2 (`frontend/`): `npm run dev`
- Open **`http://localhost:5173`**

---

## API Endpoints

- `GET /api/health` — Backend liveness & per-mode model readiness (`digit`, `number`, `character`, `word`, `text`)
- `GET /api/model-info` — Architecture and training details across models
- `GET /api/metrics` — Genuine evaluation metrics (accuracy, loss, CER, WER, confusion matrix)
- `POST /api/predict` & `POST /api/predict/digit` — Single digit (`0–9`)
- `POST /api/predict/number` — Multi-digit sequence (`123`, `20261208`)
- `POST /api/predict/character` — Isolated English alphabet (`A–Z`, `a–z`)
- `POST /api/predict/text` — Word, sentence, or multi-line paragraph (`mode: "word" | "sentence" | "paragraph"`)

---

## Running Tests

- **Backend**: `cd backend && .\.venv\Scripts\python.exe -m pytest -v`
- **Frontend**: `cd frontend && npm test && npm run build`

---

## Limitations

- On Windows machines with **Windows Application Control / Smart App Control** enabled, TensorFlow (`_pywrap_tensorflow_internal.pyd`) and Matplotlib (`_path.pyd`) DLLs are blocked by the OS. On such hosts, live inference automatically uses the genuinely trained MNIST/EMNIST Scikit-learn fallback models, while Keras CNN (`digit_model.keras`, `character_model.keras`) and CRNN+CTC (`crnn_text_model.keras`) training/inference run cleanly in WSL2, Linux, Docker, or Colab.
- Segmented fallback text recognition works best on clearly spaced block/semi-cursive handwriting; heavily joined cursive words benefit from training and running the `CRNN + BiLSTM + CTC` model (`training/train_text.py`).

## Push to GitHub & Deployment

### Push to Your GitHub Repository
Large raw dataset caches (`mnist.npz`, EMNIST `.gz`), virtual environments (`.venv`, `.venv-wsl`), `node_modules/`, and `frontend/dist/` are excluded via `.gitignore`, while the trained lightweight model artifacts (`backend/models/*.pkl` and `*.json`) are ready to commit.

```bash
cd handwritten-digit-recognizer
git init -b main
git add .
git commit -m "Complete Handwritten Digit & Text Recognition System (InkSight)"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### Deploy All-in-One on Render (Free Tier Blueprint)
The repository includes [render.yaml](render.yaml), [Dockerfile](Dockerfile), and [backend/requirements-prod.txt](backend/requirements-prod.txt) so Render builds both the React UI and Flask ML backend into one unified web service (zero CORS configuration needed, under 512 MB RAM):

1. Sign in to [Render](https://render.com) with your GitHub account.
2. Click **New + → Blueprint** and select `shivasurya982-web/handwritten`.
3. Click **Apply** — Render builds the Docker image (`frontend/dist` + Flask + Gunicorn), checks `/api/health`, and gives you a live public `https://*.onrender.com` URL.

## License

[MIT License](LICENSE)
