import pickle
import numpy as np
import streamlit as st

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Configuration
# -----------------------------
MODEL = "model.keras"
TOKENIZER = "tokenizer.pkl"
MAX_LEN = 15

# -----------------------------
# Load Model
# -----------------------------
model = load_model(MODEL)

with open(TOKENIZER, "rb") as f:
    tokenizer = pickle.load(f)

# Reverse dictionary
index_to_char = {v: k for k, v in tokenizer.word_index.items()}

# -----------------------------
# Generate Name
# -----------------------------
def generate_name(seed_text, max_chars=12):

    seed_text = seed_text.lower()

    generated = seed_text

    for _ in range(max_chars):

        sequence = tokenizer.texts_to_sequences([generated])[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=MAX_LEN,
            padding="pre"
        )

        prediction = model.predict(sequence, verbose=0)

        predicted_index = np.argmax(prediction)

        if predicted_index == 0:
            break

        next_char = index_to_char.get(predicted_index, "")

        generated += next_char

    return generated.capitalize()

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="One-to-Many RNN")

st.title("👤 Character Name Generator")
st.write("Generate a name from a starting letter or prefix.")

seed = st.text_input(
    "Enter starting letter(s)",
    value="a"
)

if st.button("Generate"):

    if seed.strip() == "":
        st.warning("Please enter at least one character.")

    else:

        name = generate_name(seed)

        st.success(f"Generated Name: {name}")