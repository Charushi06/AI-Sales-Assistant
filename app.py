import streamlit as st
import numpy as np
import sounddevice as sd
import queue
import time
import sys
import os
from faster_whisper import WhisperModel
from langchain_ollama import ChatOllama

@st.cache_resource
def load_models():
    whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=4)
    llm_model = ChatOllama(model="tinyllama", temperature=0)
    return whisper_model, llm_model

whisper, llm = load_models()

AUDIO_QUEUE = queue.Queue()
SAMPLE_RATE = 16000
BUFFER_SECONDS = 5

def audio_callback(indata, frames, time, status):
    AUDIO_QUEUE.put(indata.copy())

def transcribe_chunk(audio_chunk):
    import tempfile
    import soundfile as sf
    import uuid
    
    temp_filename = f"temp_{uuid.uuid4().hex}.wav"
    try:
        data = audio_chunk.flatten().astype('float32')
        max_vol = np.max(np.abs(data))
        if max_vol < 0.005: return ""
        data = data / max_vol 
        sf.write(temp_filename, data, 16000)
        segments, _ = whisper.transcribe(temp_filename, language="en")
        return " ".join(seg.text for seg in segments)
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

def decide_live_action(intent_str):
    tips = {
        "complaint": "ACTION: Use the 'HEARD' technique (Empathize & Resolve).",
        "greeting": "ACTION: Start strong! Mention current Airdopes promotions.",
        "inquiry": "ACTION: Keep answers concise. Ask: 'Does that help?'",
        "price_objection": "ACTION: Explain ROI before offering any discounts."
    }
    return tips.get(intent_str, "ACTION: Actively listen and take notes.")

st.set_page_config(page_title="AI Sales Coach", layout="wide")

st.title("Real-Time AI Sales Assistant")

with st.sidebar:
    st.header("Customer CRM")
    st.info("**Name:** Valued Client\n\n**Tier:** Gold Member")
    st.divider()
    run_assistant = st.toggle("Activate Live Assistant", key="run_toggle")
    
    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

if 'history' not in st.session_state:
    st.session_state.history = []

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Transcript")
    transcript_container = st.container(height=400, border=True)

with col2:
    st.subheader("AI Coaching Tips")
    tip_area = st.empty()
    st.subheader("Sentiment")
    sentiment_area = st.empty()

if run_assistant:
    stream = sd.InputStream(device=7, samplerate=SAMPLE_RATE, channels=1, callback=audio_callback)
    stream.start()
    
    st.write("Listening and analyzing...")
    
    buffer = np.zeros((0, 1))
    
    try:
        while st.session_state.run_toggle:
            while not AUDIO_QUEUE.empty():
                buffer = np.vstack([buffer, AUDIO_QUEUE.get()])

            if len(buffer) >= BUFFER_SECONDS * SAMPLE_RATE:
                chunk = buffer[:BUFFER_SECONDS * SAMPLE_RATE]
                buffer = buffer[BUFFER_SECONDS * SAMPLE_RATE:]
                
                transcript = transcribe_chunk(chunk)
                
                if transcript.strip():
                    st.session_state.history.append(transcript)
                    
                    with transcript_container:
                        st.markdown(f"**Customer:** {transcript}")
                    
                    prompt = f"Identify the intent (greeting, complaint, inquiry, price_objection) and sentiment (positive, negative, neutral): {transcript}"
                    response = llm.invoke(prompt).content.lower()
                    
                    detected_intent = "inquiry"
                    if "complaint" in response: detected_intent = "complaint"
                    elif "price" in response: detected_intent = "price_objection"
                    elif "greet" in response: detected_intent = "greeting"
                    
                    tip_area.warning(decide_live_action(detected_intent))
                    
                    if "negative" in response:
                        sentiment_area.error("NEGATIVE 😠")
                    elif "positive" in response:
                        sentiment_area.success("POSITIVE 😊")
                    else:
                        sentiment_area.write("NEUTRAL 😐")
            
            time.sleep(0.1)
            
    except Exception as e:
        st.error(f"System Error: {e}")
    finally:
        stream.stop()
        stream.close()
else:
    st.warning("System Offline. Toggle the switch in the sidebar to begin.")
    
    if st.session_state.history:
        st.divider()
        st.subheader("Post-Call Analysis & Insights")
    
        with st.spinner("Analyzing conversation for insights..."):
            full_text = " ".join(st.session_state.history)
        
            insight_prompt = f"""
            [INST] <<SYS>>
            You are a factual sales auditor. Review the transcript and provide a structured report. 
            Do not invent external products. If the transcript is short, provide brief feedback.
            <</SYS>>

            Transcript: {full_text}

            Please provide:
            1. A one-sentence summary of the call.
            2. THREE small, actionable coaching insights (e.g., "Be more direct", "Add more empathy", "Clarify pricing earlier").
            [/INST]
            """

            response = llm.invoke(insight_prompt)
            raw_output = response.content if hasattr(response, 'content') else str(response)

            clean_report = raw_output.split("[/INST]")[-1].strip()

            st.markdown("### Summary")
            if "1." in clean_report:
                parts = clean_report.split("1.", 1)
                st.write(parts[0].replace("Summary:", "").strip())
            
                st.markdown("### Auditor Insights")
                st.write("1." + parts[1]) # Put the "1." back
            else:
                st.write(clean_report)

            with open("post_call_insights.txt", "w") as f:
                f.write(f"TRANSCRIPT:\n{full_text}\n\nREPORT:\n{clean_report}")
        
            st.success("Analysis complete. Report saved.")