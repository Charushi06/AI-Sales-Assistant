import streamlit as st
import numpy as np
import soundfile as sf
import io
from faster_whisper import WhisperModel
from openai import OpenAI
import json
import os

try:
    openai_key = st.secrets["OPENAI_API_KEY"]
except (KeyError, AttributeError):
    openai_key = os.getenv("OPENAI_API_KEY")

if not openai_key:
    st.error("OpenAI API key not found! Add it to .streamlit/secrets.toml or set the environment variable.")
    st.stop()

client = OpenAI(api_key=openai_key)

@st.cache_resource
def load_whisper():
    return WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=4)

whisper = load_whisper()

st.set_page_config(page_title="AI Sales Coach", layout="wide")
st.title("AI Sales Assistant")

with st.sidebar:
    st.header("Customer CRM")
    st.info("**Name:** Valued Client\n\n**Tier:** Gold Member")
    if st.button("Clear History"):
        st.session_state.history = []
        st.experimental_rerun()

if 'history' not in st.session_state:
    st.session_state.history = []

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Transcript")
    transcript_container = st.container()

with col2:
    st.subheader("AI Coaching Tips")
    tip_area = st.empty()
    st.subheader("Sentiment")
    sentiment_area = st.empty()

def ask_ai(prompt):
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.lower()
    except Exception as e:
        if "insufficient_quota" in str(e):
            return "[Quota exceeded] AI features are temporarily unavailable."
        return f"[ERROR] Could not fetch AI response: {e}"

audio_bytes = st.audio_input("Record Customer Audio")

if audio_bytes:
    data, samplerate = sf.read(io.BytesIO(audio_bytes.read()))
    data = data.astype("float32")

    segments, _ = whisper.transcribe(data, language="en")
    transcript = " ".join(seg.text for seg in segments)

    if transcript.strip():
        st.session_state.history.append(transcript)
        with transcript_container:
            st.markdown(f"**Customer:** {transcript}")

        prompt = f"Identify the intent (greeting, complaint, inquiry, price_objection) and sentiment (positive, negative, neutral): {transcript}"
        response = ask_ai(prompt)

        detected_intent = "inquiry"
        if "complaint" in response: detected_intent = "complaint"
        elif "price" in response: detected_intent = "price_objection"
        elif "greet" in response: detected_intent = "greeting"

        tips = {
            "complaint": "ACTION: Use the 'HEARD' technique (Empathize & Resolve).",
            "greeting": "ACTION: Start strong! Mention current promotions.",
            "inquiry": "ACTION: Keep answers concise. Ask: 'Does that help?'",
            "price_objection": "ACTION: Explain ROI before offering discounts."
        }

        tip_area.warning(tips.get(detected_intent, "ACTION: Actively listen."))

        if "negative" in response:
            sentiment_area.error("NEGATIVE 😠")
        elif "positive" in response:
            sentiment_area.success("POSITIVE 😊")
        else:
            sentiment_area.write("NEUTRAL 😐")

if st.session_state.history:
    st.divider()
    st.subheader("Post-Call Insights")

    full_text = " ".join(st.session_state.history)

    insight_prompt = f"""
Return ONLY valid JSON.
No explanations.
No extra text.
Include commas between all fields.

{{
  "summary": "one sentence summary of THIS call",
  "insights": [
    "coaching insight one",
    "coaching insight two",
    "coaching insight three"
  ]
}}

Transcript:
{full_text}
"""

    response = ask_ai(insight_prompt)
    clean_report = response if isinstance(response, str) else str(response)

    try:
        data = json.loads(clean_report)

        if not data.get("insights"):
            data["insights"] = [
                "Follow up to provide additional support or information",
                "Ask clarifying questions to ensure accurate recommendations",
                "Listen actively to understand the customer's needs"
            ]

        st.markdown("### Summary")
        st.write(data.get("summary", "No summary returned."))

        st.markdown("### Insights")
        for i, insight in enumerate(data.get("insights", []), 1):
            st.write(f"{i}. {insight}")

    except json.JSONDecodeError:
        st.error("Model returned invalid JSON")
        st.write(clean_report)
