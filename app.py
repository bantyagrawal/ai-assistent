import os
import time
import uuid
import wave
import tempfile
import threading
import platform
from pathlib import Path
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from openai import OpenAI
import speech_recognition as sr

# -----------------------------
# Load Configuration
# -----------------------------
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
openai_chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

mistral_api_key = os.getenv("MISTRAL_API_KEY")
mistral_chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
mistral_api_base = os.getenv("MISTRAL_API_BASE", "https://api.mistral.ai/v1")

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
# Loopback Recording Class
# -----------------------------
class LoopbackRecorder:
    def __init__(self, state_dict, active_provider, active_model, active_key, active_base=None):
        self.state = state_dict
        self.provider = active_provider
        self.model = active_model
        self.key = active_key
        self.base = active_base
        self.running = False
        self.thread = None
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._record_loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
            
    def _record_loop(self):
        import pyaudiowpatch as pyaudio
        p = pyaudio.PyAudio()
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
            p.terminate()
            
    def _handle_utterance(self, utterance_pcm):
        """
        Processes a captured audio utterance:
        1. Transcribes it using Google STT (optimized for selected accent like en-IN).
        2. Falls back to OpenAI Whisper if Google STT fails.
        3. Instantly displays the transcribed text on the screen with a "Thinking..." status.
        4. Streams the AI answer generation chunk-by-chunk in the background.
        """
        try:
            # Convert raw PCM bytes to WAV format since speech recognition libraries expect WAV containers
            utterance_wav = pcm16_to_wav_bytes(utterance_pcm)
            
            # Retrieve active transcription engine and target language/accent from shared state
            engine = self.state.get("stt_engine", "Google STT (Free, Accent Optimized)")
            lang = self.state.get("stt_language", "en-IN")
            
            # Write WAV audio to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(utterance_wav)
                tmp_path = tmp.name
                
            text = None
            try:
                # OPTION A: Sarvam AI STT (Hinglish/Accent Optimized)
                if "Sarvam AI" in engine:
                    try:
                        import requests
                        sarvam_key = os.getenv("SARVAM_API_KEY")
                        if not sarvam_key:
                            raise ValueError("SARVAM_API_KEY not configured in .env file.")
                        
                        url = "https://api.sarvam.ai/speech-to-text"
                        headers = {
                            "api-subscription-key": sarvam_key
                        }
                        
                        # Fetch parameters from env config with safe defaults
                        stt_model = os.getenv("SARVAM_STT_MODEL", "saaras:v3")
                        stt_lang = os.getenv("SARVAM_STT_LANGUAGE_CODE", "unknown")
                        stt_mode = os.getenv("SARVAM_STT_MODE", "codemix")
                        
                        data = {
                            "model": stt_model,
                            "language_code": stt_lang,
                            "mode": stt_mode
                        }
                        
                        with open(tmp_path, "rb") as f:
                            files = {
                                "file": (os.path.basename(tmp_path), f, "audio/wav")
                            }
                            response = requests.post(url, headers=headers, files=files, data=data)
                            
                        if response.status_code == 200:
                            result = response.json()
                            text = result.get("transcript", "").strip()
                            if text:
                                print(f"STT Transcript (Sarvam): {text}")
                        else:
                            print(f"Sarvam AI STT API error {response.status_code}: {response.text}")
                    except Exception as sarvam_err:
                        print(f"Sarvam AI STT failed: {sarvam_err}. Falling back to Whisper...")

                # OPTION B: Google Speech Recognition (Free, Accent Optimized)
                elif "Google STT" in engine:
                    try:
                        import speech_recognition as sr
                        r = sr.Recognizer()
                        with sr.AudioFile(tmp_path) as source:
                            audio_data = r.record(source)
                        # recognize_google is utilized with language parameter (e.g., 'en-IN' for Indian accent)
                        text = r.recognize_google(audio_data, language=lang)
                        if text:
                            text = text.strip()
                            print(f"STT Transcript (Google): {text}")
                    except Exception as google_err:
                        print(f"Google STT failed: {google_err}. Falling back to Whisper...")
                
                # OPTION C: Fallback to OpenAI Whisper API (or if Whisper is explicitly chosen)
                if not text:
                    stt_api_key = openai_api_key if openai_api_key else self.key
                    if not stt_api_key:
                        print("No API key available for STT transcription.")
                        return
                    
                    client = OpenAI(api_key=stt_api_key)
                    with open(tmp_path, "rb") as audio_file:
                        # Technical interview vocabulary list (direct equivalent to Apple's contextualStrings)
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
                            if lang == "en-IN"
                            else f"Technical meeting speech, programming interview. Terms: {vocab_str}"
                        )
                        
                        transcript = client.audio.transcriptions.create(
                            model="whisper-1",
                            file=audio_file,
                            language="en",
                            prompt=prompt_text
                        )
                    text = transcript.text.strip()
                    print(f"STT Transcript (Whisper): {text}")
            finally:
                # Ensure the temporary file is deleted even if transcription fails/raises errors
                Path(tmp_path).unlink(missing_ok=True)
                
            if text:
                text = post_process_transcript(text)
                
            # If nothing was transcribed, stop processing
            if not text:
                return
                
            print(f"STT Transcript: {text}")
            
            # Create a unique ID for this transcript entry
            entry_id = str(uuid.uuid4())
            new_entry = {
                "id": entry_id,
                "text": text,
                "answer": "Thinking...",
                "generating": True,
                "time": time.strftime("%H:%M:%S")
            }
            # Append the entry immediately to the shared session state so it displays on screen without delay
            self.state["transcript"].append(new_entry)
            
            # Generate answer using active LLM in background with real-time streaming
            try:
                llm_client = OpenAI(api_key=self.key, base_url=self.base) if self.base else OpenAI(api_key=self.key)
                
                # Fetch custom prompt and max tokens config from shared state
                sys_prompt = self.state.get("system_prompt", "You are a helpful AI Interview Assistant. Provide clear, concise explanations, solutions, and code implementation with time/space complexities where appropriate. Format your response beautifully with clean markdown.")
                max_tokens = self.state.get("max_tokens", 400)
                
                stream = llm_client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": sys_prompt
                        },
                        {"role": "user", "content": text}
                    ],
                    max_tokens=max_tokens,
                    stream=True
                )
                
                full_answer = ""
                for chunk in stream:
                    content = chunk.choices[0].delta.content
                    if content is not None:
                        full_answer += content
                        # Mutate the dictionary reference directly in-place to avoid Streamlit Context exceptions
                        for item in self.state["transcript"]:
                            if item.get("id") == entry_id:
                                item["answer"] = full_answer
                                break
            except Exception as llm_err:
                for item in self.state["transcript"]:
                    if item.get("id") == entry_id:
                        item["answer"] = f"⚠️ Failed to generate answer: {llm_err}"
                        break
            finally:
                for item in self.state["transcript"]:
                    if item.get("id") == entry_id:
                        item["generating"] = False
                        break
            
        except Exception as e:
            print("Error processing loopback utterance:", e)

# -----------------------------
# Sidebar Configuration Settings
# -----------------------------
with st.sidebar:
    st.title("⚙️ LLM Settings")
    provider = st.selectbox(
        "Select AI Provider",
        options=["Mistral AI", "OpenAI"],
        index=0
    )
    
    if provider == "Mistral AI":
        active_key = mistral_api_key
        active_model = mistral_chat_model
        active_base = mistral_api_base
        st.info(f"Using Mistral AI model `{mistral_chat_model}`")
    else:
        active_key = openai_api_key
        active_model = openai_chat_model
        active_base = None
        st.info(f"Using OpenAI model `{openai_chat_model}`")

    st.write("---")
    st.subheader("🎙️ Speech-to-Text Settings")
    stt_engine = st.selectbox(
        "Transcription Engine",
        options=["OpenAI Whisper", "Sarvam AI (Hinglish/Accent Optimized)", "Google STT (Free, Accent Optimized)"],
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
        elif not active_key:
            st.error(f"{provider} API key not found. Please set it in your `.env` file.")
        else:
            st.success(f"AI Answer ({provider})")
            with st.spinner("Thinking..."):
                try:
                    if active_base:
                        client = OpenAI(api_key=active_key, base_url=active_base)
                    else:
                        client = OpenAI(api_key=active_key)
                    
                    def response_generator():
                        stream = client.chat.completions.create(
                            model=active_model,
                            messages=[
                                {
                                    "role": "system", 
                                    "content": system_prompt
                                },
                                {"role": "user", "content": question}
                            ],
                            max_tokens=max_tokens_val,
                            stream=True
                        )
                        for chunk in stream:
                            content = chunk.choices[0].delta.content
                            if content is not None:
                                yield content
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
            "stt_engine": "OpenAI Whisper",
            "stt_language": "en-IN"
        }

    st.write("---")
    if not st.session_state.is_listening:
        if st.button("🎙️ Start Listening", key="start_listen_btn", use_container_width=True):
            if not active_key:
                st.error(f"API Key for {provider} not configured.")
            else:
                # Reset state dict
                st.session_state.copilot_state = {
                    "current_rms": 0.0,
                    "rms_threshold": 72.0,
                    "transcript": [],
                    "stt_engine": stt_engine,
                    "stt_language": stt_language,
                    "system_prompt": system_prompt,
                    "max_tokens": max_tokens_val
                }
                
                st.session_state.recorder = LoopbackRecorder(
                    state_dict=st.session_state.copilot_state,
                    active_provider=provider,
                    active_model=active_model,
                    active_key=active_key,
                    active_base=active_base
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

        # Live Volume Level Diagnostic Indicator from shared state dict
        current_rms = st.session_state.copilot_state.get("current_rms", 0.0)
        threshold = st.session_state.copilot_state.get("rms_threshold", 72.0)
        
        col_vol1, col_vol2 = st.columns([3, 1])
        with col_vol1:
            norm_vol = min(1.0, current_rms / 500.0)
            st.progress(norm_vol)
        with col_vol2:
            st.write(f"🔉 {current_rms:.0f} / {threshold:.0f}")

    def regenerate_answer(entry_id, question_text):
        # Set generating status
        transcript_ref = st.session_state.copilot_state["transcript"]
        for item in transcript_ref:
            if item["id"] == entry_id:
                item["text"] = question_text
                item["answer"] = "Thinking..."
                item["generating"] = True
                break
                
        def run_regeneration(t_list, key, model, base, sys_prompt, max_tokens):
            try:
                llm_client = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)
                stream = llm_client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": sys_prompt
                        },
                        {"role": "user", "content": question_text}
                    ],
                    max_tokens=max_tokens,
                    stream=True
                )
                
                full_answer = ""
                for chunk in stream:
                    content = chunk.choices[0].delta.content
                    if content is not None:
                        full_answer += content
                        # Mutate in-place directly on the reference
                        for item in t_list:
                            if item.get("id") == entry_id:
                                item["answer"] = full_answer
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
            args=(transcript_ref, active_key, active_model, active_base, system_prompt, max_tokens_val),
            daemon=True
        ).start()

    st.write("---")
    st.markdown("##### 📝 Meeting Transcript & Suggested Solutions")
    
    transcript_list = st.session_state.copilot_state.get("transcript", [])
    if not transcript_list:
        st.info("No questions captured yet. Start listening to process meeting audio.")
    else:
        # Display questions and solutions in chronological order (oldest at the top, newest at the bottom)
        # to prevent older text from shifting and causing auto-scroll reading problems.
        for item in transcript_list:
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

    # Refresh the UI if we are listening or if any transcript item is currently generating/streaming
    is_generating = any(item.get("generating", False) for item in transcript_list)
    if st.session_state.get("is_listening", False) or is_generating:
        if st.session_state.get("is_listening", False):
            st.caption("🔴 Listening to device audio stream... UI will auto-refresh.")
        else:
            st.caption("⚡ Generating solution... UI will auto-refresh.")
            
        # Smooth fast-refresh when streaming response, slow-refresh otherwise to save CPU
        if is_generating:
            time.sleep(0.25)
        else:
            time.sleep(0.8)
        st.rerun()
