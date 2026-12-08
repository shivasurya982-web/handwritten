"""CRNN (CNN + BiLSTM + CTC) model architecture for variable-length handwriting."""

from __future__ import annotations

from typing import Tuple


def build_crnn_models(
    img_height: int = 32,
    img_width: int = 128,
    num_chars: int = 62,
    learning_rate: float = 0.001,
) -> Tuple[object, object]:
    """Build both the CRNN inference model and CTC-loss training model.

    Architecture:
        Input (32 x 128 x 1)
        -> 4x Conv2D + BatchNorm + MaxPooling2D (downsampling height 32->2, width 128->32)
        -> Permute & Reshape into 32 horizontal timesteps
        -> Dense(128, relu) + Dropout(0.25)
        -> 2x Bidirectional(LSTM(128, return_sequences=True))
        -> Dense(num_chars + 1, softmax)  [+1 for CTC blank token]
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    image_input = layers.Input(
        shape=(img_height, img_width, 1), name="image_input", dtype="float32"
    )

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(image_input)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # 16 x 64

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # 8 x 32

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 1))(x)  # 4 x 32

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 1))(x)  # 2 x 32

    # Convert spatial map (H=2, W=32, C=128) -> (timesteps=32, features=256)
    x = layers.Permute((2, 1, 3))(x)
    x = layers.Reshape((img_width // 4, (img_height // 16) * 128))(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.25)
    )(x)
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.25)
    )(x)

    y_pred = layers.Dense(
        num_chars + 1, activation="softmax", name="ctc_softmax"
    )(x)

    inference_model = models.Model(
        inputs=image_input, outputs=y_pred, name="handwriting_crnn"
    )

    # CTC training graph inputs
    labels_input = layers.Input(name="label_input", shape=(None,), dtype="int32")
    input_length = layers.Input(name="input_length", shape=(1,), dtype="int32")
    label_length = layers.Input(name="label_length", shape=(1,), dtype="int32")

    def ctc_loss_fn(args):
        y_p, lbls, in_len, lbl_len = args
        return tf.keras.backend.ctc_batch_cost(lbls, y_p, in_len, lbl_len)

    ctc_loss = layers.Lambda(ctc_loss_fn, output_shape=(1,), name="ctc_loss")(
        [y_pred, labels_input, input_length, label_length]
    )

    training_model = models.Model(
        inputs=[image_input, labels_input, input_length, label_length],
        outputs=ctc_loss,
        name="handwriting_crnn_trainer",
    )
    training_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={"ctc_loss": lambda y_true, y_pred_loss: y_pred_loss},
    )

    return inference_model, training_model
