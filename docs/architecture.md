# System Architecture — Handwritten Text & Digit Recognition System

## 1. High-Level Overview

The upgraded **HandwritingAI** system supports five recognition modes across a unified React + Flask + OpenCV + TensorFlow/Scikit-learn architecture:

| Mode | Scope | Preprocessing & Segmentation | Primary Deep Learning Model | Local Windows Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **1. Single Digit** | `0`–`9` | Grayscale, polarity inversion, Otsu/adaptive threshold, `20×20` crop + COM `28×28` | Keras CNN (`digit_model.keras`) | Scikit-learn MNIST MLP (`fallback_mlp.pkl`) |
| **2. Multi-Digit Number** | e.g. `123`, `20261208` | Deskew + connected-component + valley-splitting left-to-right segmentation | Keras CNN per digit | Scikit-learn MNIST MLP per digit |
| **3. Alphabet** | `A–Z`, `a–z` (52 classes) | EMNIST orientation-aligned `28×28` centering | Keras CNN (`character_model.keras`) | Scikit-learn EMNIST MLP (`character_fallback_mlp.pkl`) |
| **4. Word** | e.g. `HELLO`, `STUDENT` | Deskew + height-normalized `32×128` tensor (or character segmentation) | Keras CRNN (CNN + BiLSTM + CTC) | Segmented EMNIST 62-class MLP (`alphanum_fallback_mlp.pkl`) |
| **5. Sentence / Paragraph** | Multi-line text | Horizontal line segmentation (`\n`) + adaptive word-gap segmentation (`" "`) | CRNN + CTC per word | Segmented EMNIST 62-class MLP per word |

## 2. Architecture Diagram

```mermaid
flowchart TB
    User["User (Draw Canvas or Upload Image)"] --> UI["React + Vite Frontend (ModeSelector, DrawingCanvas, ImageUpload)"]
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

    M45 -->|"Primary (Linux/WSL2)"| CRNN["CRNN: CNN + BiLSTM + CTC (crnn.py, ctc_decoder.py)"]
    M45 -->|"Fallback (Windows SAC)"| EMNIST62["EMNIST 62-Class Character Fallback"]
```

## 3. Startup Model Loading & API Endpoints

All available trained models are loaded **once at Flask startup** inside `RecognizerHub.load_all()`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | API liveness + per-mode readiness (`digit`, `number`, `character`, `word`, `text`) |
| `GET` | `/api/model-info` | Architecture metadata for digit, character, and text models |
| `GET` | `/api/metrics` | Genuine evaluation metrics (accuracy, loss, CER, WER, confusion matrix) |
| `POST` | `/api/predict` & `/api/predict/digit` | Mode 1: Single digit (`0`–`9`) |
| `POST` | `/api/predict/number` | Mode 2: Multi-digit sequence preserving left-to-right order |
| `POST` | `/api/predict/character` | Mode 3: Isolated English letter (`A`–`Z`, `a`–`z`) |
| `POST` | `/api/predict/text` | Modes 4 & 5: Handwritten word, sentence, or multi-line paragraph |
