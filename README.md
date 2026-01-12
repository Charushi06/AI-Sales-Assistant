# AI-Powered Real-Time Sales Assistant 🚀

An intelligent dashboard designed to help sales representatives by providing live transcriptions, sentiment analysis, and dynamic coaching tips using Local AI.

## ✨ Features
- **Real-Time STT:** Powered by `Faster-Whisper` for low-latency transcription.
- **AI Coaching:** Provides "Live Nudges" based on customer intent (Complaints, Inquiries, etc.).
- **Local LLM:** Uses `TinyLlama` via Ollama for privacy and offline processing.
- **Post-Call Insights:** Generates a structured summary and actionable auditor insights.

## 🛠️ Installation
1. Install [Ollama](https://ollama.com/) and run `ollama run tinyllama`.
2. Clone this repo: `git clone <your-repo-link>`
3. Install dependencies: `pip install -r requirements.txt`
4. Run the app: `streamlit run app.py`