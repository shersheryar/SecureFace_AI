 # SecureFace AI — Multi-Modal Biometric Access Control

SecureFace AI is a research-grade Streamlit application that combines face recognition, active pose-based liveness checks, and rPPG pulse analysis to deliver anti-spoofing access control with real-time dashboards and analytics.

## Features
- InsightFace (RetinaFace + ArcFace) for detection and 512-D embeddings
- Multi-modal liveness: pose challenge state machine + rPPG pulse extraction
- Vector search with ChromaDB and metadata storage via SQLite/SQLAlchemy
- Enrollment, live scanner, and analytics pages in Streamlit
- Command-center themed UI with quick stats and recent activity feed

## Project Structure
- `app.py` — main dashboard and navigation
- `pages/1_👤_Enrollment.py` — capture embeddings and register users
- `pages/2_📹_Live_Scanner.py` — real-time verification with liveness
- `pages/3_📊_Analytics.py` — usage and spoof-attempt analytics
- `utils/ai_engine.py` — InsightFace wrapper for detection/embeddings
- `utils/liveness.py` — active pose challenge + rPPG liveness pipeline
- `utils/database.py` — SQLite metadata DB and ChromaDB vector store helpers
- `requirements.txt` — pinned runtime dependencies

## Prerequisites
- Python 3.12+
- Camera access for Streamlit WebRTC (for live scanning)
- (Optional) GPU with CUDA if you switch to GPU ONNXRuntime providers

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Note: The first run will download InsightFace model assets; keep the session online until it finishes. Data folders (`data/secureface.db`, `data/chromadb/`) are created at runtime and are gitignored.

## Running the app
```bash
source .venv/bin/activate
streamlit run app.py
```
Then open the local URL Streamlit prints (default `http://localhost:8501`).

## Usage
- **Enrollment:** add users and capture multiple embeddings per identity.
- **Live Scanner:** verify faces in real time with active liveness + rPPG; logs are written to SQLite and vectors to ChromaDB.
- **Analytics:** view recent entries, spoof attempts, and usage stats.

## Configuration & secrets
- Streamlit secrets (API keys, etc.) should go in `.streamlit/secrets.toml` (gitignored).
- Database and vector store paths default to `data/secureface.db` and `data/chromadb/` via `utils/database.py`.

## Troubleshooting
- If `insightface` cannot find GPU, it will fall back to CPU. To force GPU, install `onnxruntime-gpu` and ensure CUDA drivers are present.
- WebRTC failures are often browser permission issues—allow camera/mic access.

## Contributing / License
Contribution guidelines and license are not specified yet; feel free to add your preferred license file and PR workflow.

