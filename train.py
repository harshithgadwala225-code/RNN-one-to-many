import os
import pickle
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Configuration
# -----------------------------
DATASET = "names.txt"
MODEL = "model.keras"
TOKENIZER = "tokenizer.pkl"

MAX_WORDS = 1000
MAX_LEN = 15

# -----------------------------
# Load Dataset
# -----------------------------
with open(DATASET, "r", encoding="utf-8") as f:
    names = [line.strip().lower() for line in f if line.strip()]

# -----------------------------
# Tokenizer (Character Level)
# -----------------------------
tokenizer = Tokenizer(
    char_level=True,
    lower=True
)

tokenizer.fit_on_texts(names)

vocab_size = len(tokenizer.word_index) + 1

print("Vocabulary Size:", vocab_size)

# -----------------------------
# Create Training Sequences
# -----------------------------
X = []
y = []

for name in names:

    encoded = tokenizer.texts_to_sequences([name])[0]

    for i in range(1, len(encoded)):

        input_seq = encoded[:i]
        output = encoded[i]

        input_seq = pad_sequences(
            [input_seq],
            maxlen=MAX_LEN,
            padding="pre"
        )[0]

        X.append(input_seq)
        y.append(output)

X = np.array(X)
y = np.array(y)

print("Training Samples:", X.shape)

# -----------------------------
# Build RNN Model
# -----------------------------
model = Sequential()

model.add(
    Embedding(
        input_dim=vocab_size,
        output_dim=32,
        input_length=MAX_LEN
    )
)

model.add(
    SimpleRNN(
        64,
        activation="tanh"
    )
)

model.add(
    Dense(
        vocab_size,
        activation="softmax"
    )
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Train
# -----------------------------
model.fit(
    X,
    y,
    epochs=100,
    batch_size=16,
    verbose=1
)

# -----------------------------
# Save Model
# -----------------------------
model.save(MODEL)

with open(TOKENIZER, "wb") as f:
    pickle.dump(tokenizer, f)

print("Model Saved Successfully!")