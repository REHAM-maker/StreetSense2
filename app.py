"""StreetSense - complaint category suggestion app (Streamlit).

Run:  streamlit run app.py

Needs, in the same folder:
  - clean_split.csv   (made by the notebook; columns: text, category, split)
  - model.pkl         (OPTIONAL: the saved final_lr pipeline from the notebook).
                      If it is missing, the app trains the same model from the CSV.
"""
import os
import re

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

DATA_FILE = "clean_split.csv"
MODEL_FILE = "model.pkl"
MIN_WORDS = 4          # same rule used when cleaning the data
LOW_CONFIDENCE = 0.40  # below this we ask a human to double-check

EXAMPLES = {
    "Streetlight": "The street light near my house has been off for two weeks and the road is very dark at night.",
    "Garbage": "Garbage has not been collected for days and it is piling up near the market, causing a bad smell.",
    "Pothole": "There is a big pothole in the middle of the main road and bikes are slipping every day.",
}

st.set_page_config(page_title="StreetSense", page_icon="🏙️", layout="centered")


# ---------------------------------------------------------------- model ----
def build_pipeline():
    """Same settings as the notebook (TF-IDF + Logistic Regression, C=5)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
            ngram_range=(1, 2), min_df=2, max_features=50000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=5)),
    ])


@st.cache_data(show_spinner=False)
def load_train_data():
    """Training complaints (used for the 'similar complaints' feature)."""
    if not os.path.exists(DATA_FILE):
        return None
    df = pd.read_csv(DATA_FILE)
    if "split" in df.columns:
        df = df[df["split"] == "train"]
    return df[["text", "category"]].dropna().reset_index(drop=True)


@st.cache_resource(show_spinner="Loading the model... (first run can take a minute)")
def load_model():
    if os.path.exists(MODEL_FILE):
        return joblib.load(MODEL_FILE)
    train = load_train_data()
    if train is None:
        return None
    model = build_pipeline()
    model.fit(train["text"], train["category"])
    joblib.dump(model, MODEL_FILE)  # next runs are fast
    return model


@st.cache_resource(show_spinner=False)
def load_neighbors(_model):
    """Nearest-neighbour index over the training complaints (cosine)."""
    train = load_train_data()
    if train is None:
        return None, None
    vectors = _model.named_steps["tfidf"].transform(train["text"])
    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(vectors)
    return nn, train


# -------------------------------------------------------------- helpers ----
def clean(text: str) -> str:
    return text.lower().strip()


def check_input(text: str):
    """Return (ok, message). Input validation with friendly messages."""
    text = text.strip()
    if not text:
        return False, "Please type your complaint first."
    if not re.search(r"[a-zA-Z]", text):
        return False, ("The model understands **English only** for now, so it can't read this text. "
                       "Please write the complaint in English.")
    if len(text.split()) < MIN_WORDS:
        return False, (f"Your complaint is too short (less than {MIN_WORDS} words). "
                       "Please add more detail: what is the problem and where is it?")
    return True, ""


def top3(model, text: str):
    probs = model.predict_proba([clean(text)])[0]
    order = probs.argsort()[::-1][:3]
    return [(model.classes_[i], float(probs[i])) for i in order]


def similar(model, text: str, n: int = 5):
    nn, train = load_neighbors(model)
    if nn is None:
        return None
    vec = model.named_steps["tfidf"].transform([clean(text)])
    dist, idx = nn.kneighbors(vec, n_neighbors=n)
    return pd.DataFrame({
        "Similar complaint": train["text"].iloc[idx[0]].values,
        "Category": train["category"].iloc[idx[0]].values,
        "Similarity": (1 - dist[0]).round(2),
    })


def set_example(text):
    st.session_state["complaint"] = text


# ------------------------------------------------------------------- UI ----
st.title("🏙️ StreetSense")
st.write("Describe a local problem (garbage, road damage, streetlights...) "
         "and get a **suggested category**, plus similar past complaints.")
st.caption("Predictions are suggestions to help staff. They are not official decisions.")

model = load_model()
if model is None:
    st.error(f"Could not find `{MODEL_FILE}` or `{DATA_FILE}` next to app.py. "
             "Please copy them from the team repository and refresh the page.")
    st.stop()

st.subheader("1. Write your complaint")
st.text_area(
    "Complaint (in English)",
    key="complaint",
    height=130,
    placeholder="Example: The street light near my house has been off for two weeks...",
    label_visibility="collapsed",
)

st.caption("No idea what to write? Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (name, example) in zip(cols, EXAMPLES.items()):
    col.button(name, on_click=set_example, args=(example,), use_container_width=True)

if st.button("Suggest category", type="primary", use_container_width=True):
    text = st.session_state.get("complaint", "")
    ok, message = check_input(text)
    if not ok:
        st.warning(message)
    else:
        results = top3(model, text)
        best, confidence = results[0]

        st.subheader("2. Result")
        c1, c2 = st.columns(2)
        c1.metric("Suggested category", best)
        c2.metric("Confidence", f"{confidence:.0%}")

        if confidence < LOW_CONFIDENCE:
            st.info("The model is **not very sure** about this one. "
                    "Please check the other options below, or add more detail to the complaint.")
        else:
            st.success("The model is fairly confident. A person should still confirm the final decision.")

        st.markdown("**Top 3 options**")
        chart_df = pd.DataFrame(
            {"Probability": [p for _, p in results]},
            index=[c for c, _ in results],
        )
        st.bar_chart(chart_df, horizontal=True)

        st.subheader("3. Similar past complaints")
        st.caption("Useful to spot duplicates and problems that keep coming back.")
        sim = similar(model, text)
        if sim is None:
            st.info(f"`{DATA_FILE}` was not found, so similar complaints are unavailable.")
        else:
            st.dataframe(sim, hide_index=True, use_container_width=True)

with st.expander("About & limitations"):
    st.markdown(
        "- Trained on real complaints from **Bengaluru, India** (2019-2022). "
        "It does not represent Egyptian issues and does **not understand Arabic**.\n"
        "- The model reads the **words only**. It does not understand meaning, "
        "so it can miss complaints phrased in unusual ways.\n"
        "- Similar-complaint search matches shared words, not meaning.\n"
        "- Predictions are suggestions. A human makes the final decision."
    )
