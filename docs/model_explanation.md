# Model Architectures & HTR Concepts Explained

## 1. Isolated Digit & Character CNN (`train.py`, `train_characters.py`)

- **Input**: `28 × 28 × 1` grayscale image scaled to `[0.0, 1.0]`.
- **Feature Extractor**: Two blocks of `Conv2D(32/64, 3×3, ReLU)` + `MaxPooling2D(2×2)` + `Dropout(0.25)`.
- **Classifier Head**: `Flatten()` → `Dense(128/256, ReLU)` → `Dropout` → `Dense(num_classes, Softmax)` (`10` classes for MNIST digits; `52` classes `A–Z, a–z` for EMNIST ByClass).
- **EMNIST Orientation Note**: NIST stores EMNIST images transposed (`90°` rotated and flipped). `fix_emnist_orientation()` transposes training/test arrays so EMNIST matches upright user drawings, and `emnist-byclass-mapping.txt` maps numeric indices to ASCII characters (`10–35 -> A–Z`, `36–61 -> a–z`).

## 2. OpenCV Preprocessing & Segmentation (`preprocessing/`)

1. **Polarity & Thresholding**: Automatically detects light-paper vs. dark-background inputs; uses Otsu thresholding on clean canvases and Gaussian Adaptive Thresholding on uneven camera photos.
2. **Deskewing**: Uses `cv2.minAreaRect` on multi-character lines to correct mild slant (`±15°`).
3. **Line Segmentation**: Horizontal projection profile splits paragraphs into top-to-bottom lines while merging diacritics/dots (`i`, `j`) with their parent line.
4. **Word Segmentation**: Adaptive inter-word gap thresholding on vertical projections splits each line into left-to-right words.
5. **Character Segmentation**: `cv2.connectedComponentsWithStats` + vertical valley splitting separates touching characters while keeping `i`/`j` dots merged.

## 3. Sequence Text Recognition: CRNN + BiLSTM + CTC (`crnn.py`, `ctc_decoder.py`)

For variable-length handwritten words without assuming fixed character slots:
- **CNN Backbone**: 4 `Conv2D + BatchNormalization + MaxPooling2D` stages shrink `32 × 128` word images down to `32` horizontal time-step feature vectors.
- **BiLSTM Sequence Layers**: Two `Bidirectional(LSTM(128))` layers read stroke context left-to-right and right-to-left across the word.
- **CTC Loss & Decoding**: Connectionist Temporal Classification (`ctc_batch_cost`) aligns variable-width characters with `32` time-steps using a blank token (`|`). At inference, `ctc_greedy_decode` or `ctc_beam_search_decode` collapses repeated characters and drops blanks.
- **Evaluation Metrics**:
  - **CER (Character Error Rate)**: Levenshtein character edits divided by reference character length.
  - **WER (Word Error Rate)**: Levenshtein word edits divided by reference word count.
