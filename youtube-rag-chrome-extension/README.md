# YouTube Transcript RAG Chrome Extension

A Chrome Manifest V3 extension + local FastAPI backend that converts the supplied notebook RAG pipeline into an interactive assistant for the YouTube video currently open in Chrome.

## Architecture

1. Chrome popup reads the active YouTube URL.
2. `POST /ask` sends the URL and question to FastAPI.
3. Backend extracts the video ID and fetches captions with `youtube-transcript-api`.
4. Transcript is split into 1000-character chunks with 200 overlap.
5. `local sentence-transformers/all-MiniLM-L6-v2 embeddings` embeddings are stored in an in-memory FAISS index.
6. The top 4 similar chunks are retrieved.
7. `grok-4.7` answers only from those transcript chunks.
8. The FAISS store is cached in memory for repeat questions on the same video.

## Folder structure

```text
youtube-rag-chrome-extension/
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   └── .env.example
├── extension/
│   ├── manifest.json
│   ├── popup.html
│   ├── popup.js
│   └── styles.css
├── .gitignore
└── README.md
```

## 1. Backend setup

Use Python 3.10+.

### Windows PowerShell

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with a NEW xAI/Grok API key:

```env
XAI_API_KEY=your_new_key_here
```

Start the API:

```powershell
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/health`; it should return `{"status":"ok"}`.

## 2. Load the Chrome extension

1. Open `chrome://extensions`.
2. Enable **Developer mode**.
3. Click **Load unpacked**.
4. Select the `extension` folder from this project.
5. Open a YouTube video with captions/transcript available.
6. Click the extension icon, enter a question, and click **Ask video**.

## Important security note

The original uploaded script contained an xAI/Grok API key directly in source code. This project intentionally does not copy that key. Revoke/rotate the exposed key in your xAI/Grok account and put the replacement only in `backend/.env`. Never place an xAI/Grok key in Chrome extension JavaScript because extension source is visible to users.

## Notes

- The first question for a video is slower because transcript chunks are embedded and indexed. Later questions reuse the in-memory index while the backend process is running.
- Videos with captions disabled or unavailable cannot be queried with this transcript-based design.
- For production deployment, host the backend over HTTPS, restrict CORS to your extension/domain, add authentication/rate limits, and change `API_URL` in `extension/popup.js`.
