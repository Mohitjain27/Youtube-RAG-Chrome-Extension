import os
import re
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from openai import OpenAI


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. "
        "Add your Groq API key to backend/.env"
    )


# ============================================================
# 2. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="YouTube Transcript RAG API - Groq",
    description="RAG system for asking questions about YouTube videos.",
    version="3.0.0",
)


# Allow Chrome extension to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 3. LOCAL EMBEDDING MODEL
# ============================================================

# Embeddings run locally.
# No OpenAI API key is required for embeddings.

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# 4. GROQ CLIENT
# ============================================================

# Groq supports an OpenAI-compatible API.

groq_client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)


# ============================================================
# 5. TEXT SPLITTER
# ============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)


# ============================================================
# 6. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a helpful assistant for answering questions about a YouTube video.

You will receive transcript context retrieved from the video.

Rules:

1. Answer ONLY using information available in the transcript context.
2. Do not invent information.
3. Do not use outside knowledge.
4. If the transcript context does not contain enough information,
   respond with:

   "I don't know based on this video's transcript."

5. Give clear and easy-to-understand answers.
"""


# ============================================================
# 7. REQUEST AND RESPONSE MODELS
# ============================================================

class AskRequest(BaseModel):
    video_url: str
    question: str


class AskResponse(BaseModel):
    video_id: str
    answer: str


# ============================================================
# 8. EXTRACT YOUTUBE VIDEO ID
# ============================================================

def extract_video_id(url_or_id: str) -> str:

    value = url_or_id.strip()

    # User directly provides an 11-character YouTube video ID
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/shorts/([A-Za-z0-9_-]{11})",
        r"youtube\.com/embed/([A-Za-z0-9_-]{11})",
        r"youtube\.com/live/([A-Za-z0-9_-]{11})",
    ]

    for pattern in patterns:

        match = re.search(pattern, value)

        if match:
            return match.group(1)

    raise ValueError(
        "Could not find a valid YouTube video ID in the provided URL."
    )


# ============================================================
# 9. GET YOUTUBE TRANSCRIPT
# ============================================================

def get_transcript_text(video_id: str) -> str:

    api = YouTubeTranscriptApi()

    try:

        # First try English transcript
        transcript = api.fetch(
            video_id,
            languages=["en"],
        )

        text = " ".join(
            item.text
            for item in transcript
        )

        return text

    except NoTranscriptFound:

        # If English transcript is unavailable,
        # try another available transcript.

        transcript_list = api.list(video_id)

        available_transcript = next(
            iter(transcript_list),
            None,
        )

        if available_transcript is None:
            raise NoTranscriptFound(video_id, ["en"], {})

        # Translate to English if possible
        if available_transcript.is_translatable:

            available_transcript = (
                available_transcript.translate("en")
            )

        fetched_transcript = available_transcript.fetch()

        text = " ".join(
            item.text
            for item in fetched_transcript
        )

        return text


# ============================================================
# 10. BUILD VECTOR DATABASE
# ============================================================

@lru_cache(maxsize=12)
def build_vector_store(video_id: str):

    # Get transcript
    transcript = get_transcript_text(video_id)

    if not transcript.strip():

        raise ValueError(
            "The transcript for this video is empty."
        )

    # Split transcript into chunks
    chunks = splitter.create_documents(
        [transcript]
    )

    if not chunks:

        raise ValueError(
            "Could not create transcript chunks."
        )

    # Convert chunks to embeddings
    # and store them in FAISS
    vector_store = FAISS.from_documents(
        chunks,
        embeddings,
    )

    return vector_store


# ============================================================
# 11. ASK GROQ
# ============================================================

def ask_groq(
    context: str,
    question: str,
) -> str:

    user_prompt = f"""
TRANSCRIPT CONTEXT:

{context}


USER QUESTION:

{question}
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],

        temperature=0.2,
    )

    answer = response.choices[0].message.content

    if not answer:
        return "No answer was generated."

    return answer.strip()


# ============================================================
# 12. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "YouTube RAG backend is running.",
        "provider": "Groq",
        "model": GROQ_MODEL,
    }


# ============================================================
# 13. HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "llm": "Groq",
        "model": GROQ_MODEL,
        "embeddings": "sentence-transformers/all-MiniLM-L6-v2",
        "vector_store": "FAISS",
    }


# ============================================================
# 14. MAIN RAG ENDPOINT
# ============================================================

@app.post(
    "/ask",
    response_model=AskResponse,
)
def ask(request: AskRequest):

    # --------------------------------------------------------
    # Validate question
    # --------------------------------------------------------

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    # --------------------------------------------------------
    # Validate video URL
    # --------------------------------------------------------

    if not request.video_url.strip():

        raise HTTPException(
            status_code=400,
            detail="YouTube video URL cannot be empty.",
        )

    try:

        # ----------------------------------------------------
        # STEP 1
        # Extract YouTube video ID
        # ----------------------------------------------------

        video_id = extract_video_id(
            request.video_url
        )


        # ----------------------------------------------------
        # STEP 2
        # Download transcript and build/load FAISS
        # ----------------------------------------------------

        vector_store = build_vector_store(
            video_id
        )


        # ----------------------------------------------------
        # STEP 3
        # Create retriever
        # ----------------------------------------------------

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 4
            },
        )


        # ----------------------------------------------------
        # STEP 4
        # Retrieve relevant transcript chunks
        # ----------------------------------------------------

        retrieved_docs = retriever.invoke(
            request.question
        )


        if not retrieved_docs:

            return AskResponse(
                video_id=video_id,
                answer=(
                    "I don't know based on this "
                    "video's transcript."
                ),
            )


        # ----------------------------------------------------
        # STEP 5
        # Combine retrieved chunks
        # ----------------------------------------------------

        context = "\n\n".join(
            document.page_content
            for document in retrieved_docs
        )


        # ----------------------------------------------------
        # STEP 6
        # Send context + question to Groq
        # ----------------------------------------------------

        answer = ask_groq(
            context=context,
            question=request.question,
        )


        # ----------------------------------------------------
        # STEP 7
        # Return answer to Chrome extension
        # ----------------------------------------------------

        return AskResponse(
            video_id=video_id,
            answer=answer,
        )


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except TranscriptsDisabled:

        raise HTTPException(
            status_code=422,
            detail=(
                "Transcripts/captions are disabled "
                "for this YouTube video."
            ),
        )


    except NoTranscriptFound:

        raise HTTPException(
            status_code=422,
            detail=(
                "No usable transcript was found "
                "for this YouTube video."
            ),
        )


    except VideoUnavailable:

        raise HTTPException(
            status_code=404,
            detail="The YouTube video is unavailable.",
        )


    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


    except Exception as exc:

        print(
            f"Unexpected error: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail=f"Failed to process video: {str(exc)}",
        )