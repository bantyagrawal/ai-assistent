import os
import time
import uuid
import wave
import tempfile
import threading
import platform
from pathlib import Path
from typing import Optional
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
import speech_recognition as sr
import requests

pyaudio = None
if platform.system() == "Windows":
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        pass

@st.cache_resource
def get_pyaudio_instance():
    if pyaudio is not None:
        try:
            return pyaudio.PyAudio()
        except Exception as e:
            print("Failed to initialize PyAudio:", e)
    return None

# -----------------------------
# Load Configuration
# -----------------------------
load_dotenv()
DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


# -----------------------------
# Utterance Detector
# -----------------------------
class UtteranceDetector:
    def __init__(
        self,
        silence_rms_threshold: float = 50.0,
        silence_hangover_chunks: int = 10,
        min_speech_chunks: int = 3,
        max_utterance_chunks: int = 150,
    ):
        self.silence_rms_threshold = silence_rms_threshold
        self.silence_hangover_chunks = silence_hangover_chunks
        self.min_speech_chunks = min_speech_chunks
        self.max_utterance_chunks = max_utterance_chunks

        self._buffer = bytearray()
        self._speaking = False
        self._silence_count = 0
        self._speech_count = 0

    def is_speech_active(self, pcm16_chunk: bytes) -> bool:
        if not pcm16_chunk:
            return False
        samples = np.frombuffer(pcm16_chunk, dtype=np.int16)
        if len(samples) == 0:
            return False
            
        # Convert to float32 for calculations to prevent overflow during squaring
        samples_f = samples.astype(np.float32)
        
        # Precompute threshold squared to eliminate expensive square root (sqrt) operations
        threshold_squared = self.silence_rms_threshold ** 2
        
        # Divide 100ms chunk (1600 samples) into 5 sub-windows of 20ms (320 samples each).
        # This prevents fast/rapid spoken syllables from being averaged out by surrounding silence.
        window_size = 320
        num_windows = len(samples_f) // window_size
        if num_windows == 0:
            mean_sq = np.mean(samples_f ** 2)
            return mean_sq > threshold_squared
            
        for i in range(num_windows):
            sub_samples = samples_f[i * window_size : (i + 1) * window_size]
            mean_sq = np.mean(sub_samples ** 2)
            if mean_sq > threshold_squared:
                return True
                
        return False

    def process_chunk(self, pcm16_chunk: bytes) -> bytes | None:
        # Check sub-windows to remain sensitive to fast, quick spoken words
        is_speech = self.is_speech_active(pcm16_chunk)

        if is_speech:
            self._speaking = True
            self._silence_count = 0
            self._speech_count += 1
            self._buffer += pcm16_chunk

            if self._speech_count >= self.max_utterance_chunks:
                utterance = bytes(self._buffer)
                self._reset()
                return utterance
            return None

        if self._speaking:
            self._buffer += pcm16_chunk
            self._silence_count += 1

            if self._silence_count >= self.silence_hangover_chunks:
                utterance = bytes(self._buffer) if self._speech_count >= self.min_speech_chunks else None
                self._reset()
                return utterance

        return None

    def _reset(self) -> None:
        self._buffer = bytearray()
        self._speaking = False
        self._silence_count = 0
        self._speech_count = 0

# -----------------------------
# CSS Styling (Premium Dark Mode)
# -----------------------------
st.markdown(
"""
<style>
body {
    overflow: hidden;
}

/* Close Button Styling */
#close-btn {
    position: fixed;
    top: 15px;
    right: 15px;
    background: rgba(128, 128, 128, 0.1);
    border: 1px solid rgba(128, 128, 128, 0.2);
    color: #888888;
    border-radius: 50%;
    width: 32px;
    height: 32px;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    z-index: 999999;
    transition: all 0.2s ease-in-out;
}

#close-btn:hover {
    background: #ef4444;
    color: white;
    border-color: #ef4444;
    transform: scale(1.1);
    box-shadow: 0 0 10px rgba(239, 68, 68, 0.5);
}

#close-btn:active {
    transform: scale(0.95);
}

/* Custom Styling for Streamlit Buttons */
div[data-testid="stButton"] button {
    border-radius: 8px;
    transition: all 0.2s ease-in-out;
}

div[data-testid="stButton"] button:hover {
    border-color: #3b82f6;
    color: #3b82f6;
}

.main-title {
    margin-top: 40px;
}

.transcript-card {
    background: rgba(255, 255, 255, 0.05);
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 10px;
    border-left: 5px solid #3b82f6;
}

.timestamp {
    font-size: 0.8em;
    color: #888888;
}

.answer-card {
    background: rgba(59, 130, 246, 0.1);
    border: 1px solid rgba(59, 130, 246, 0.3);
    border-radius: 8px;
    padding: 10px;
    margin-top: 5px;
}

@keyframes pulse {
    0% { opacity: 0.6; }
    50% { opacity: 1; }
    100% { opacity: 0.6; }
}

.generating-text {
    animation: pulse 1.5s infinite ease-in-out;
    color: #eab308;
    font-weight: 500;
}

/* Floating Action Button (FAB) for Start/Stop Listening */
.st-key-start_listen_btn, .st-key-stop_listen_btn {
    position: fixed !important;
    bottom: 25px !important;
    right: 25px !important;
    z-index: 999999 !important;
    width: auto !important;
}

.st-key-start_listen_btn button, .st-key-stop_listen_btn button {
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4) !important;
    border-radius: 30px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    height: 46px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: all 0.2s ease-in-out !important;
}

.st-key-start_listen_btn button {
    background: #1e293b !important;
    border: 1px solid #3b82f6 !important;
    color: #3b82f6 !important;
}

.st-key-start_listen_btn button:hover {
    background: #3b82f6 !important;
    color: white !important;
    transform: scale(1.05) !important;
}

.st-key-stop_listen_btn button {
    background: #ef4444 !important;
    border: 1px solid #ef4444 !important;
    color: white !important;
}

.st-key-stop_listen_btn button:hover {
    background: #dc2626 !important;
    border-color: #dc2626 !important;
    transform: scale(1.05) !important;
}
</style>
""",
    unsafe_allow_html=True
)

st.markdown('<button id="close-btn" title="Close Application">✕</button>', unsafe_allow_html=True)
components.html(
    """
    <script>
        const parentDoc = window.parent.document;
        const interval = setInterval(() => {
            const btn = parentDoc.getElementById("close-btn");
            if (btn) {
                clearInterval(interval);
                btn.onclick = function() {
                    if (window.parent.pywebview && window.parent.pywebview.api) {
                        window.parent.pywebview.api.close_app();
                    } else {
                        console.error("pywebview API not found on parent window.");
                    }
                };
            }
        }, 100);
    </script>
    """,
    height=0,
    width=0
)

# -----------------------------
# Helper Functions
# -----------------------------
def resample_raw_pcm(pcm_bytes, in_rate=48000, in_channels=2, target_rate=16000):
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    
    # Downmix multi-channel stream to mono
    if in_channels > 1:
        samples = samples.reshape(-1, in_channels)
        samples = np.mean(samples, axis=1).astype(np.int16)
    else:
        samples = samples.copy()
    
    # Resample audio to 16kHz mono PCM16
    if in_rate != target_rate:
        if in_rate % target_rate == 0:
            # Optimize: use slice decimation for clean multiples (48kHz -> 16kHz downsamples by exact factor of 3)
            # This runs in 0ms (view creation) instead of creating coordinates and doing linear interp math.
            factor = in_rate // target_rate
            samples = samples[::factor]
        else:
            # High performance fallback: avoid linspace coordinates generation by using arange math
            duration = len(samples) / in_rate
            num_samples = int(duration * target_rate)
            samples = np.interp(
                np.arange(num_samples) * (in_rate / target_rate),
                np.arange(len(samples)),
                samples
            ).astype(np.int16)
        
    return samples.tobytes()

def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """
    Converts raw PCM16 bytes to a WAV container and applies DSP optimizations:
    1. Dynamic Gain Normalization (equalizes volume levels for quiet speakers).
    2. Pre-emphasis High-Pass Filter (sharpens high-frequency consonant sounds for better intelligibility).
    """
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    
    if len(samples) > 0:
        # Step 1: Gain Normalization to -1 dB target peak
        max_val = np.max(np.abs(samples))
        if max_val > 100:  # Only normalize if signal has content (avoids boosting line hum)
            target_amplitude = 32767.0 * 0.90  # 90% peak capacity (-1 dB)
            scale = target_amplitude / max_val
            scale = min(scale, 8.0)  # Limit amplification gain to 8x to avoid noise floor pickup
            samples = (samples * scale).clip(-32768, 32767).astype(np.int16)

        # Step 2: High-pass pre-emphasis filter to sharpen consonants (s, t, p, ch, etc.)
        # Equation: y[t] = x[t] - alpha * x[t-1]
        if len(samples) > 1:
            samples_float = samples.astype(np.float32)
            emphasized = np.zeros_like(samples_float)
            emphasized[0] = samples_float[0]
            emphasized[1:] = samples_float[1:] - 0.96 * samples_float[:-1]
            
            # Re-normalize to prevent clipping after accentuating frequencies
            max_emp = np.max(np.abs(emphasized))
            if max_emp > 0:
                emphasized = (emphasized * (target_amplitude / max_emp)).clip(-32768, 32767)
            samples = emphasized.astype(np.int16)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp_path = tmp.name
    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(samples.tobytes())
        return Path(tmp_path).read_bytes()
    finally:
        Path(tmp_path).unlink(missing_ok=True)

def post_process_transcript(text: str) -> str:
    """
    Applies case-insensitive regex corrections to clean up common speech-to-text
    misrecognitions of technical vocabulary terms (equivalent to Apple's SFSpeechRecognizer bias).
    """
    if not text:
        return text
    
    replacements = {
        "swift ui": "SwiftUI",
        "ui kit": "UIKit",
        "dispatch queue": "DispatchQueue",
        "operation queue": "OperationQueue",
        "rest api": "REST API",
        "mvvm": "MVVM",
        "ci cd": "CI/CD",
        "git": "Git",
        "xcode": "Xcode",
        "grpc": "gRPC",
        "web socket": "WebSocket",
        "websocket": "WebSocket",
        "postgres": "PostgreSQL",
        "postgresql": "PostgreSQL",
        "microservices": "microservices",
        "async await": "async await",
        "retain cycle": "retain cycle",
        "weak self": "weak self",
        "dependency injection": "dependency injection",
        "closures": "closures",
        "protocols": "protocols",
        "generics": "generics",
        "delegate pattern": "delegate pattern",
        "singleton": "singleton",
        "kubernetes": "Kubernetes",
        "docker": "Docker",
        "react": "React",
        "typescript": "TypeScript",
        "graphql": "GraphQL",
        "redis": "Redis"
    }
    
    import re
    result = text
    for target, replacement in replacements.items():
        # Prevent partial matching inside larger words (e.g., matching "git" in "digital")
        pattern = re.compile(rf"\b{re.escape(target)}\b", re.IGNORECASE)
        result = pattern.sub(replacement, result)
        
    # Specially correct "5th" to "Swift" if standard iOS keywords are present in sentence
    if any(k in result.lower() for k in ["ui", "code", "app", "develop", "ios", "xcode", "swift"]):
        pattern_5th = re.compile(r"\b5th\b", re.IGNORECASE)
        result = pattern_5th.sub("Swift", result)
        
    return result

# -----------------------------
# Call Backend Stream Helper
# -----------------------------
def call_backend_stream(
    backend_url: str,
    input_type: str,
    text: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    provider: str = "Mistral AI",
    model: Optional[str] = None,
    stt_engine: str = "Google STT (Free, Accent Optimized)",
    stt_language: str = "en-IN",
    system_prompt: str = "",
    max_tokens: int = 400,
):
    import requests
    payload = {
        "input_type": input_type,
        "text": text,
        "provider": provider,
        "model": model,
        "stt_engine": stt_engine,
        "stt_language": stt_language,
        "system_prompt": system_prompt,
        "max_tokens": str(max_tokens),
    }
    
    files = None
    if input_type == "audio" and audio_bytes:
        files = {
            "audio": ("utterance.wav", audio_bytes, "audio/wav")
        }
        
    try:
        response = requests.post(
            f"{backend_url.rstrip('/')}/api/process",
            data=payload,
            files=files,
            stream=True,
            timeout=120
        )
        
        if response.status_code != 200:
            yield ("error", f"⚠️ Backend Error ({response.status_code}): {response.text}")
            return
            
        buffer = ""
        transcript_found = False
        
        for chunk in response.iter_content(chunk_size=None):
            if not chunk:
                continue
            chunk_str = chunk.decode("utf-8", errors="ignore")
            
            if input_type == "audio" and not transcript_found:
                buffer += chunk_str
                if "[TRANSCRIPT_END]\n" in buffer:
                    parts = buffer.split("[TRANSCRIPT_END]\n", 1)
                    header = parts[0].strip()
                    
                    if header.startswith("TRANSCRIPT:"):
                        transcribed = header[len("TRANSCRIPT:"):]
                    else:
                        transcribed = header
                        
                    transcript_found = True
                    yield ("transcript", transcribed)
                    
                    llm_part = parts[1]
                    if llm_part:
                        yield ("llm", llm_part)
                else:
                    # Still buffering transcript header
                    pass
            else:
                yield ("llm", chunk_str)
                
    except Exception as e:
        yield ("error", f"⚠️ Connection Error: {str(e)}")

# -----------------------------
# Loopback Recording Class
# -----------------------------
class LoopbackRecorder:
    def __init__(self, state_dict, active_provider, active_model):
        self.state = state_dict
        self.provider = active_provider
        self.model = active_model
        self.running = False
        self.thread = None
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._record_loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.2)
            
    def _record_loop(self):
        p = get_pyaudio_instance()
        if not p:
            print("PyAudio is not initialized or not supported on this platform.")
            return
        try:
            # Locate default speakers loopback
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            
            loopback_dev = None
            for loopback in p.get_loopback_device_info_generator():
                if default_speakers["name"] in loopback["name"]:
                    loopback_dev = loopback
                    break
            if not loopback_dev:
                for loopback in p.get_loopback_device_info_generator():
                    loopback_dev = loopback
                    break
            
            if not loopback_dev:
                print("No loopback device found.")
                return
                
            channels = loopback_dev["maxInputChannels"]
            rate = int(loopback_dev["defaultSampleRate"])
            
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=loopback_dev["index"],
                frames_per_buffer=1024
            )
            
            # Load threshold from environment variables (default to 50.0 for better sensitivity to fast speech)
            silence_threshold = float(os.getenv("INTERVIEW_LOW_RMS_THRESHOLD", "50.0"))
            
            # Load silence duration and convert to chunks (1 chunk = 100ms) for optimized response timing
            silence_ms = float(os.getenv("REALTIME_SILENCE_DURATION_MS", "600.0"))
            silence_hangover = max(4, int(silence_ms / 100.0))
            
            detector = UtteranceDetector(
                silence_rms_threshold=silence_threshold,
                silence_hangover_chunks=silence_hangover,
                min_speech_chunks=3
            )
            print(f"Loopback audio listening thread active (silence threshold: {silence_threshold}, hangover: {silence_hangover} chunks)...")
            
            audio_buffer = bytearray()
            
            while self.running:
                try:
                    # Dynamically read all available frames to prevent buffer backlog and latency build-up
                    available = stream.get_read_available()
                    if available <= 0:
                        time.sleep(0.01)
                        continue
                        
                    data = stream.read(available, exception_on_overflow=False)
                    if not data:
                        continue
                        
                    # Calculate and update current RMS level to shared state for visual debugging
                    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                    rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) > 0 else 0.0
                    self.state["current_rms"] = rms
                    self.state["rms_threshold"] = silence_threshold
                    
                    # Downmix and Resample raw loopback audio to 16kHz mono pcm
                    resampled = resample_raw_pcm(data, in_rate=rate, in_channels=channels, target_rate=16000)
                    audio_buffer.extend(resampled)
                    
                    # Accumulate and slice chunks of 3200 bytes (100ms at 16kHz mono PCM16)
                    chunk_size = 3200
                    while len(audio_buffer) >= chunk_size:
                        chunk = bytes(audio_buffer[:chunk_size])
                        audio_buffer = audio_buffer[chunk_size:]
                        
                        utterance = detector.process_chunk(chunk)
                        if utterance:
                            print("Utterance detected from meeting, processing...")
                            # Spawn a separate thread to prevent blocking the real-time audio capture loop
                            threading.Thread(
                                target=self._handle_utterance,
                                args=(utterance,),
                                daemon=True
                            ).start()
                except Exception as ex:
                    print("Error in background recording chunk processing:", ex)
                    time.sleep(0.1)
                    
            stream.stop_stream()
            stream.close()
        except Exception as e:
            print("Error in loopback recording thread:", e)
        finally:
            # Do not call p.terminate() since it is a cached resource
            pass
            
    def _handle_utterance(self, utterance_pcm):
        """
        Processes a captured audio utterance:
        1. Transcribes it using Google STT locally (if chosen).
        2. Offloads transcription to backend for Whisper/Sarvam.
        3. Streams the AI answer generation from backend.
        """
        try:
            # Convert raw PCM bytes to WAV format since speech recognition libraries expect WAV containers
            utterance_wav = pcm16_to_wav_bytes(utterance_pcm)
            
            # Retrieve active transcription engine and target language/accent from shared state
            engine = self.state.get("stt_engine", "Google STT (Free, Accent Optimized)")
            lang = self.state.get("stt_language", "en-IN")
            
            text = None
            
            # OPTION A: Google STT (Free, Accent Optimized) - Run locally
            if "Google STT" in engine:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(utterance_wav)
                    tmp_path = tmp.name
                try:
                    import speech_recognition as sr
                    r = sr.Recognizer()
                    with sr.AudioFile(tmp_path) as source:
                        audio_data = r.record(source)
                    text = r.recognize_google(audio_data, language=lang)
                    if text:
                        text = text.strip()
                        print(f"STT Transcript (Local Google): {text}")
                except Exception as google_err:
                    print("Local Google STT failed:", google_err)
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            
            # Create a unique ID for this transcript entry
            entry_id = str(uuid.uuid4())
            new_entry = {
                "id": entry_id,
                "text": text if text else "Processing speech...",
                "answer": "Thinking...",
                "generating": True,
                "time": time.strftime("%H:%M:%S")
            }
            # Append the entry immediately to the shared session state
            self.state["transcript"].append(new_entry)
            
            # Now call backend helper to process either text or audio
            backend_url = self.state.get("backend_url", "http://localhost:8000")
            provider = self.provider
            model = self.model
            sys_prompt = self.state.get("system_prompt", "")
            max_tokens = self.state.get("max_tokens", 400)
            
            input_type = "text" if text else "audio"
            audio_data_to_send = None if text else utterance_wav
            
            stream = call_backend_stream(
                backend_url=backend_url,
                input_type=input_type,
                text=text,
                audio_bytes=audio_data_to_send,
                provider=provider,
                model=model,
                stt_engine=engine,
                stt_language=lang,
                system_prompt=sys_prompt,
                max_tokens=max_tokens
            )
            
            full_answer = ""
            for msg_type, val in stream:
                if msg_type == "transcript":
                    # Update text entry in transcript
                    for item in self.state["transcript"]:
                        if item.get("id") == entry_id:
                            item["text"] = post_process_transcript(val)
                            break
                elif msg_type == "llm":
                    full_answer += val
                    for item in self.state["transcript"]:
                        if item.get("id") == entry_id:
                            item["answer"] = full_answer
                            break
                elif msg_type == "error":
                    for item in self.state["transcript"]:
                        if item.get("id") == entry_id:
                            item["answer"] = val
                            break
                            
        except Exception as e:
            print("Error processing loopback utterance:", e)
        finally:
            # Mark generating as false
            for item in self.state["transcript"]:
                if item.get("id") == entry_id:
                    item["generating"] = False
                    break

# -----------------------------
# Sidebar Configuration Settings
# -----------------------------
with st.sidebar:
    st.title("⚙️ Connection & LLM Settings")
    
    # Backend URL Input
    backend_url = st.text_input(
        "Backend Server URL",
        value=st.session_state.get("backend_url", DEFAULT_BACKEND_URL),
        key="backend_url_input"
    )
    st.session_state.backend_url = backend_url
    
    # Check Health
    backend_connected = False
    health_data = {}
    try:
        health_res = requests.get(f"{backend_url.rstrip('/')}/health", timeout=2)
        if health_res.status_code == 200:
            backend_connected = True
            health_data = health_res.json()
    except Exception:
        pass
        
    if backend_connected:
        st.success("🟢 Connected to Backend")
        # Display which keys are configured on backend for transparency
        configured_keys = []
        if health_data.get("openai_configured"):
            configured_keys.append("OpenAI")
        if health_data.get("mistral_configured"):
            configured_keys.append("Mistral")
        if health_data.get("sarvam_configured"):
            configured_keys.append("Sarvam")
        if configured_keys:
            st.caption(f"Server Keys Active: {', '.join(configured_keys)}")
    else:
        st.error("🔴 Backend Disconnected")
        st.caption("Please start/deploy the FastAPI backend and configure the URL.")
        
    st.write("---")
    
    provider = st.selectbox(
        "Select AI Provider",
        options=["Mistral AI"],
        index=0
    )
    
    model_options = ["mistral-large-latest", "open-mixtral-8x22b", "mistral-small-latest"]
    active_model = st.selectbox("Mistral Model", options=model_options, index=0)
    st.info(f"Using Mistral model `{active_model}` on backend")

    st.write("---")
    st.subheader("🎙️ Speech-to-Text Settings")
    stt_engine = st.selectbox(
        "Transcription Engine",
        options=["Google STT (Free, Accent Optimized)", "Sarvam AI (Hinglish/Accent Optimized)"],
        index=0
    )
    
    stt_language = "en-IN"
    if stt_engine == "Google STT (Free, Accent Optimized)":
        stt_lang_option = st.selectbox(
            "Target Accent / Language",
            options=["English (India) - en-IN", "English (United States) - en-US", "English (United Kingdom) - en-GB"],
            index=0
        )
        stt_language = stt_lang_option.split(" - ")[-1]
    else:
        stt_language = "en-IN"

    st.write("---")
    st.subheader("💡 Answer Settings")
    response_length = st.selectbox(
        "Response Length & Style",
        options=["Short & Concise (Hint Style)", "Detailed & Explanatory"],
        index=0
    )
    
    if response_length == "Short & Concise (Hint Style)":
        system_prompt = "You are a helpful AI Interview Assistant. Keep your answers extremely brief, concise, and direct (target under 2-3 short paragraphs or quick bullet points). Focus on providing the core answer immediately so it can be read in under 15 seconds. Only provide essential code snippets if explicitly requested. Use clean markdown formatting."
        max_tokens_val = 400
    else:
        system_prompt = "You are a helpful AI Interview Assistant. Provide clear, detailed, and comprehensive explanations, solutions, and code implementation with time/space complexities. Format your response beautifully with clean markdown."
        max_tokens_val = 1500

# -----------------------------
# Main Application UI
# -----------------------------
st.markdown(
    """
    <h2 class="main-title">
    🤖 AI Interview Assistant
    </h2>
    """,
    unsafe_allow_html=True
)

tab_manual, tab_copilot = st.tabs(["💬 Manual Assistant", "🎙️ Live Meeting Co-Pilot"])

# --- TAB 1: Manual Assistant ---
with tab_manual:
    question = st.text_area(
        "Interview Question",
        height=120,
        key="manual_question"
    )

    if st.button("Generate Answer", key="manual_generate_btn"):
        if not question.strip():
            st.warning("Please enter a question first.")
        elif not backend_connected:
            st.error("Backend server is disconnected. Please check your Backend URL in the sidebar.")
        else:
            st.success(f"AI Answer ({provider})")
            with st.spinner("Thinking..."):
                try:
                    def response_generator():
                        stream = call_backend_stream(
                            backend_url=backend_url,
                            input_type="text",
                            text=question.strip(),
                            provider=provider,
                            model=active_model,
                            stt_engine=stt_engine,
                            stt_language=stt_language,
                            system_prompt=system_prompt,
                            max_tokens=max_tokens_val
                        )
                        for msg_type, val in stream:
                            if msg_type == "llm":
                                yield val
                            elif msg_type == "error":
                                yield val
                    st.write_stream(response_generator())
                except Exception as e:
                    st.error(f"Failed to generate answer: {e}")

# --- TAB 2: Live Meeting Co-Pilot ---
with tab_copilot:
    st.markdown("### 🎙️ Live Meeting Co-Pilot")
    if platform.system() != "Windows":
        st.warning("⚠️ The Live Meeting Co-Pilot feature requires local hardware speaker loopback capture and is only supported when running the app locally on Windows.")
        st.info("You can still use the **Manual Assistant** tab in this cloud environment to type questions and get suggestions. To use the real-time meeting audio capture, please clone and run the project locally on a Windows machine.")
        st.stop()
        
    st.caption("Takes meeting audio as loopback input (naturally ignoring your physical microphone input) and suggests answers to the interviewer's questions in real-time.")
    

    
    if "is_listening" not in st.session_state:
        st.session_state.is_listening = False
    if "recorder" not in st.session_state:
        st.session_state.recorder = None
    if "copilot_state" not in st.session_state:
        st.session_state.copilot_state = {
            "current_rms": 0.0,
            "rms_threshold": 72.0,
            "transcript": [],
            "stt_engine": "Google STT (Free, Accent Optimized)",
            "stt_language": "en-IN"
        }

    st.write("---")
    if not st.session_state.is_listening:
        if st.button("🎙️ Start Listening", key="start_listen_btn", use_container_width=True):
            if not backend_connected:
                st.error("Backend server is disconnected. Please connect the backend before starting.")
            else:
                # Reset state dict
                st.session_state.copilot_state = {
                    "current_rms": 0.0,
                    "rms_threshold": 72.0,
                    "transcript": [],
                    "stt_engine": stt_engine,
                    "stt_language": stt_language,
                    "system_prompt": system_prompt,
                    "max_tokens": max_tokens_val,
                    "backend_url": backend_url
                }
                
                st.session_state.recorder = LoopbackRecorder(
                    state_dict=st.session_state.copilot_state,
                    active_provider=provider,
                    active_model=active_model
                )
                st.session_state.recorder.start()
                st.session_state.is_listening = True
                st.rerun()
    else:
        if st.button("🛑 Stop Listening", key="stop_listen_btn", use_container_width=True):
            if st.session_state.recorder:
                st.session_state.recorder.stop()
                st.session_state.recorder = None
            st.session_state.is_listening = False
            st.rerun()

        # Update config dynamically in case user changed it in the sidebar
        st.session_state.copilot_state["stt_engine"] = stt_engine
        st.session_state.copilot_state["stt_language"] = stt_language
        st.session_state.copilot_state["system_prompt"] = system_prompt
        st.session_state.copilot_state["max_tokens"] = max_tokens_val

    def regenerate_answer(entry_id, question_text):
        # Set generating status
        transcript_ref = st.session_state.copilot_state["transcript"]
        for item in transcript_ref:
            if item["id"] == entry_id:
                item["text"] = question_text
                item["answer"] = "Thinking..."
                item["generating"] = True
                break
                
        def run_regeneration(t_list, backend_url, provider, model, sys_prompt, max_tokens):
            try:
                stream = call_backend_stream(
                    backend_url=backend_url,
                    input_type="text",
                    text=question_text,
                    provider=provider,
                    model=model,
                    system_prompt=sys_prompt,
                    max_tokens=max_tokens
                )
                
                full_answer = ""
                for msg_type, val in stream:
                    if msg_type == "llm":
                        full_answer += val
                        for item in t_list:
                            if item.get("id") == entry_id:
                                item["answer"] = full_answer
                                break
                    elif msg_type == "error":
                        for item in t_list:
                            if item.get("id") == entry_id:
                                item["answer"] = val
                                break
            except Exception as llm_err:
                print(f"Error in regeneration thread: {llm_err}")
                for item in t_list:
                    if item.get("id") == entry_id:
                        item["answer"] = f"⚠️ Failed to generate answer: {llm_err}"
                        break
            finally:
                for item in t_list:
                    if item.get("id") == entry_id:
                        item["generating"] = False
                        break

        threading.Thread(
            target=run_regeneration,
            args=(
                transcript_ref,
                st.session_state.backend_url,
                provider,
                active_model,
                system_prompt,
                max_tokens_val
            ),
            daemon=True
        ).start()

    # Dynamic run interval for the fragment
    transcript_list = st.session_state.copilot_state.get("transcript", [])
    active_generating = any(item.get("generating", False) for item in transcript_list)
    run_interval = 0.5 if (st.session_state.is_listening or active_generating) else None

    @st.fragment(run_every=run_interval)
    def render_live_copilot():
        # Live Volume Level Diagnostic Indicator from shared state dict
        if st.session_state.is_listening:
            current_rms = st.session_state.copilot_state.get("current_rms", 0.0)
            threshold = st.session_state.copilot_state.get("rms_threshold", 72.0)
            
            col_vol1, col_vol2 = st.columns([3, 1])
            with col_vol1:
                norm_vol = min(1.0, current_rms / 500.0)
                st.progress(norm_vol)
            with col_vol2:
                st.write(f"🔉 {current_rms:.0f} / {threshold:.0f}")

        st.write("---")
        st.markdown("##### 📝 Meeting Transcript & Suggested Solutions")
        
        t_list = st.session_state.copilot_state.get("transcript", [])
        if not t_list:
            st.info("No questions captured yet. Start listening to process meeting audio.")
        else:
            # Display questions and solutions in chronological order (oldest at the top, newest at the bottom)
            for item in t_list:
                st.markdown(
                    f"""
                    <div class="transcript-card">
                        <span class="timestamp">[{item['time']}] Interviewer question:</span><br>
                        <strong>"{item['text']}"</strong>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Allow user to edit the transcribed question and regenerate (placed before answer)
                with st.expander("✏️ Edit Question & Resubmit", expanded=False):
                    edited_text = st.text_area(
                        "Correct question text:",
                        value=item["text"],
                        key=f"edit_val_{item['id']}",
                        label_visibility="collapsed"
                    )
                    if st.button("🔄 Resubmit", key=f"edit_btn_{item['id']}"):
                        if edited_text.strip():
                            regenerate_answer(item["id"], edited_text.strip())
                            st.rerun()

                if item.get("generating", False) and item['answer'] == "Thinking...":
                    st.markdown(
                        f"""
                        <div style="margin-top: 8px; font-size: 0.9em; background: rgba(255,255,255,0.03); padding: 8px; border-radius: 5px;">
                            <span class="generating-text">⏳ Thinking & generating answer...</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    if item.get("generating", False):
                        st.markdown("💡 **Suggested Solution (Generating...):**")
                    else:
                        st.markdown("**Suggested Solution:**")
                    st.markdown(item['answer'])

        # Show status caption inside the fragment
        current_generating = any(item.get("generating", False) for item in t_list)
        if st.session_state.get("is_listening", False) or current_generating:
            if st.session_state.get("is_listening", False):
                st.caption("🔴 Listening to device audio stream... UI will auto-refresh.")
            else:
                st.caption("⚡ Generating solution... UI will auto-refresh.")

        # Trigger full rerun once generation finishes to turn off interval polling
        if run_interval is not None and not st.session_state.is_listening and not current_generating:
            st.rerun()

    # Call the fragment function to render the copilot area
    render_live_copilot()
