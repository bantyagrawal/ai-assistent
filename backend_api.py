import os
import tempfile
import asyncio
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI
import requests

# Load environment variables
load_dotenv()

# Initialize FastAPI App
app = FastAPI(title="AI Interview Assistant Backend API", version="1.0.0")

# Enable CORS for all domains so local streamlit client can connect easily
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Keys from Env
openai_api_key = os.getenv("OPENAI_API_KEY")

mistral_api_key = os.getenv("MISTRAL_API_KEY")
mistral_chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
mistral_api_base = os.getenv("MISTRAL_API_BASE", "https://api.mistral.ai/v1")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "mistral_configured": bool(mistral_api_key),
        "sarvam_configured": bool(os.getenv("SARVAM_API_KEY"))
    }

async def stream_generator(
    input_type: str,
    text: Optional[str],
    audio_file_path: Optional[str],
    provider: str,
    model: str,
    stt_engine: str,
    stt_language: str,
    system_prompt: str,
    max_tokens: int,
):
    try:
        transcribed_text = ""

        # -----------------------------
        # Step 1: Transcription (If Audio)
        # -----------------------------
        if input_type == "audio" and audio_file_path:
            if not os.path.exists(audio_file_path):
                yield f"⚠️ Backend Error: Audio file path not found\n[TRANSCRIPT_END]\n"
                return

            if "Sarvam AI" in stt_engine:
                sarvam_key = os.getenv("SARVAM_API_KEY")
                if not sarvam_key:
                    yield "⚠️ Backend Error: SARVAM_API_KEY not configured on server.\n[TRANSCRIPT_END]\n"
                    return
                
                url = "https://api.sarvam.ai/speech-to-text"
                headers = {"api-subscription-key": sarvam_key}
                
                # Fetch parameters from env config with safe defaults
                sarvam_model = os.getenv("SARVAM_STT_MODEL", "saaras:v3")
                sarvam_lang = os.getenv("SARVAM_STT_LANGUAGE_CODE", "unknown")
                sarvam_mode = os.getenv("SARVAM_STT_MODE", "codemix")
                
                data = {
                    "model": sarvam_model,
                    "language_code": sarvam_lang,
                    "mode": sarvam_mode
                }
                
                # Call Sarvam API (blocking call run in executor)
                def call_sarvam():
                    with open(audio_file_path, "rb") as f:
                        files = {"file": (os.path.basename(audio_file_path), f, "audio/wav")}
                        return requests.post(url, headers=headers, files=files, data=data)

                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, call_sarvam)
                
                if response.status_code == 200:
                    result = response.json()
                    transcribed_text = result.get("transcript", "").strip()
                else:
                    yield f"⚠️ Backend Error (Sarvam AI STT {response.status_code}): {response.text}\n[TRANSCRIPT_END]\n"
                    return

            elif "OpenAI Whisper" in stt_engine:
                # Default STT: OpenAI Whisper
                stt_api_key = openai_api_key
                if not stt_api_key:
                    yield "⚠️ Backend Error: OpenAI API Key not configured on server for Whisper STT.\n[TRANSCRIPT_END]\n"
                    return
                
                client = OpenAI(api_key=stt_api_key)
                
                def call_whisper():
                    with open(audio_file_path, "rb") as audio_file:
                        tech_vocab = [
                            "Swift", "SwiftUI", "UIKit", "DispatchQueue", "OperationQueue",
                            "Kubernetes", "Docker", "React", "TypeScript", "GraphQL",
                            "PostgreSQL", "Redis", "microservices", "REST API", "async await",
                            "closures", "protocols", "generics", "dependency injection", "MVVM",
                            "Combine", "CoreData", "WebSocket", "gRPC", "CI/CD", "Git", "Xcode",
                            "ARC", "retain cycle", "weak self", "delegate pattern", "singleton"
                        ]
                        vocab_str = ", ".join(tech_vocab)
                        
                        prompt_text = (
                            f"Technical meeting speech, programming interview. Accent: Indian English. Terms: {vocab_str}"
                            if stt_language == "en-IN"
                            else f"Technical meeting speech, programming interview. Terms: {vocab_str}"
                        )
                        
                        return client.audio.transcriptions.create(
                            model="whisper-1",
                            file=audio_file,
                            language="en",
                            prompt=prompt_text
                        )
                
                loop = asyncio.get_event_loop()
                transcript = await loop.run_in_executor(None, call_whisper)
                transcribed_text = transcript.text.strip()
            else:
                yield f"⚠️ Backend Error: STT Engine '{stt_engine}' is not supported for server-side audio processing.\n[TRANSCRIPT_END]\n"
                return

            if not transcribed_text:
                yield "⚠️ Backend Error: Could not transcribe audio (no speech detected).\n[TRANSCRIPT_END]\n"
                return

            # Yield transcript to the client
            yield f"TRANSCRIPT:{transcribed_text}\n[TRANSCRIPT_END]\n"
            text_to_process = transcribed_text
        else:
            text_to_process = text

        # -----------------------------
        # Step 2: LLM Text Completion
        # -----------------------------
        if not text_to_process:
            yield "⚠️ Backend Error: No question text provided to process."
            return

        # Determine which API Keys / Clients to use
        if provider == "Mistral AI":
            active_key = mistral_api_key
            active_model = model or mistral_chat_model
            active_base = mistral_api_base
        elif provider == "OpenAI":
            active_key = openai_api_key
            active_model = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
            active_base = None
        else:
            yield f"⚠️ Backend Error: Provider '{provider}' is not supported or has been disabled."
            return

        if not active_key:
            yield f"⚠️ Backend Error: API key for {provider} not configured on the backend server."
            return

        # Async Client for completions
        async_client = AsyncOpenAI(api_key=active_key, base_url=active_base) if active_base else AsyncOpenAI(api_key=active_key)
        
        stream = await async_client.chat.completions.create(
            model=active_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text_to_process}
            ],
            max_tokens=max_tokens,
            stream=True
        )

        async for chunk in stream:
            content = chunk.choices[0].delta.content
            if content is not None:
                yield content

    except Exception as e:
        yield f"⚠️ Backend Error: {str(e)}"
    finally:
        # Cleanup temporary audio file if it was created
        if audio_file_path and os.path.exists(audio_file_path):
            try:
                os.unlink(audio_file_path)
            except Exception:
                pass

@app.post("/api/process")
async def process_request(
    input_type: str = Form("text"),
    text: Optional[str] = Form(None),
    audio: Optional[UploadFile] = File(None),
    provider: str = Form("Mistral AI"),
    model: Optional[str] = Form(None),
    stt_engine: str = Form("Google STT (Free, Accent Optimized)"),
    stt_language: str = Form("en-IN"),
    system_prompt: str = Form("You are a helpful AI Interview Assistant."),
    max_tokens: int = Form(400)
):
    audio_file_path = None
    if input_type == "audio" and audio:
        # Save uploaded audio file to a temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await audio.read())
            audio_file_path = tmp.name

    return StreamingResponse(
        stream_generator(
            input_type=input_type,
            text=text,
            audio_file_path=audio_file_path,
            provider=provider,
            model=model,
            stt_engine=stt_engine,
            stt_language=stt_language,
            system_prompt=system_prompt,
            max_tokens=max_tokens
        ),
        media_type="text/plain"
    )

if __name__ == "__main__":
    import uvicorn
    # Get port from environment or default to 8000
    port = int(os.getenv("PORT", 8000))
    print(f"Starting FastAPI backend server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
