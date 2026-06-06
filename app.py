import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 300

st.set_page_config(
    page_title="Medical AI Assistant",
    page_icon="🩺",
    layout="wide"
)

# ---------- LOAD ASSETS ----------

@st.cache_resource
def load_assets():

    model = tf.keras.models.load_model(
        "medical_model.keras",
        compile=False
    )

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    return model, tokenizer, encoder


model, tokenizer, encoder = load_assets()
st.write("Model Output Shape:", model.output_shape)
st.write("Tokenizer Words:", len(tokenizer.word_index))
st.write("Classes:", encoder.classes_)

# ---------- HEADER ----------

st.markdown("""
<h1 style='text-align:center;color:#0E7490'>
🩺 Intelligent Medical Report Understanding System
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center;font-size:18px'>
Deep Learning Powered Clinical Report Classification
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------- SIDEBAR ----------

with st.sidebar:

    st.image(
        "https://img.icons8.com/color/96/hospital-3.png",
        width=100
    )

    st.header("Project Info")

    st.success("Model Loaded")

    st.write(
        """
        Predicts medical specialty
        from clinical reports using:

        ✅ Embeddings

        ✅ Positional Encoding

        ✅ Multi Head Attention

        ✅ Deep Learning
        """
    )

# ---------- MAIN LAYOUT ----------

col1, col2 = st.columns([2,1])

with col1:

    report = st.text_area(
        "📄 Enter Medical Report",
        height=320,
        placeholder="""
Patient presents with acute chest pain.
ECG findings suggest ischemic changes.
Blood pressure elevated.
Cardiology consultation recommended.
"""
    )

with col2:

    st.info(
        f"Supported Classes: {len(encoder.classes_)}"
    )

    st.metric(
        "Maximum Tokens",
        MAX_LEN
    )

    st.write("### Example")

    st.code(
        """
Patient suffered acute stroke.
Weakness in left arm.
MRI shows ischemic changes.
        """
    )

# ---------- PREDICTION ----------

if st.button(
    "🔍 Analyze Report",
    use_container_width=True
):

    if len(report.strip()) == 0:

        st.warning(
            "Please enter a report."
        )

    else:

        seq = tokenizer.texts_to_sequences(
            [report]
        )

        padded = pad_sequences(
            seq,
            maxlen=MAX_LEN,
            padding="post",
            truncating="post"
        )

        pred = model.predict(
            padded,
            verbose=0
        )[0]

        class_id = np.argmax(pred)

        specialty = encoder.inverse_transform(
            [class_id]
        )[0]

        confidence = float(
            pred[class_id]
        )

        st.divider()

        c1, c2 = st.columns(2)

        with c1:

            st.success(
                f"Predicted Specialty: {specialty}"
            )

        with c2:

            st.metric(
                "Confidence",
                f"{confidence*100:.2f}%"
            )

        st.subheader(
            "📊 Prediction Confidence"
        )

        prob_df = pd.DataFrame({
            "Specialty": encoder.classes_,
            "Probability": pred
        })

        prob_df = prob_df.sort_values(
            by="Probability",
            ascending=False
        )

        st.bar_chart(
            prob_df.set_index(
                "Specialty"
            )
        )

        st.subheader(
            "🏆 Top Predictions"
        )

        for i in range(
            min(3, len(prob_df))
        ):

            st.write(
                f"**{i+1}. {prob_df.iloc[i]['Specialty']}** "
                f"({prob_df.iloc[i]['Probability']*100:.2f}%)"
            )

        st.subheader(
            "📋 AI Interpretation"
        )

        st.info(
            f"""
            The report appears most related to
            **{specialty}** with a confidence
            of **{confidence*100:.2f}%**.
            """
        )

st.divider()

st.caption(
    "Developed using TensorFlow, NLP and Attention Mechanisms"
)