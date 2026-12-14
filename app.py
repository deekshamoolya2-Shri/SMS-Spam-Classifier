import streamlit as st
import joblib
from datetime import datetime

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/sms_spam_model.joblib")

model = load_model()

# -----------------------------
# SESSION HISTORY
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f7ff, #eef2ff);
}

.main-title {
    text-align: center;
    color: #18264a;
    font-size: 38px;
    font-weight: 800;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
}

.result-spam {
    background-color: #fee2e2;
    color: #991b1b;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 20px;
    font-weight: bold;
}

.result-ham {
    background-color: #dcfce7;
    color: #166534;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 20px;
    font-weight: bold;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    '<div class="main-title">📩 SMS Spam Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart message detection powered by Machine Learning</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# -----------------------------
# MESSAGE INPUT
# -----------------------------
st.subheader("🔍 Analyse your message")

message = st.text_area(
    "Enter your SMS message below:",
    placeholder="Example: Congratulations! You won a free prize...",
    height=130
)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔎 Check Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        prediction = model.predict([message])[0]

        st.session_state.history.append({
            "message": message,
            "prediction": prediction,
            "time": datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        })

        st.subheader("📊 Analysis Result")

        if prediction == "spam":
            st.markdown(
                '<div class="result-spam">⚠️ SPAM MESSAGE DETECTED</div>',
                unsafe_allow_html=True
            )
            st.write("This message may be unwanted or fraudulent.")

        else:
            st.markdown(
                '<div class="result-ham">✅ NORMAL MESSAGE (HAM)</div>',
                unsafe_allow_html=True
            )
            st.write("The model classified this message as normal.")

# -----------------------------
# MESSAGE HISTORY
# -----------------------------
st.divider()
st.subheader("🕘 Recent Message History")

if st.session_state.history:

    for item in reversed(st.session_state.history[-10:]):

        with st.expander(
            f"{item['prediction'].upper()} | {item['time']}"
        ):
            st.write("**Message:**", item["message"])

            if item["prediction"] == "spam":
                st.error("Spam detected")
            else:
                st.success("Normal message")

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("Your analysed messages will appear here.")

# -----------------------------
# FOOTER
# -----------------------------
st.divider()

st.markdown(
    '<div class="footer">Built with Python | Scikit-learn | Streamlit</div>',
    unsafe_allow_html=True
)