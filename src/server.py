import io
import json
import edge_tts
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, Response
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel, decode_audio
from pydantic import BaseModel
from partner import get_reply
from g2p import text_to_phonemes
from phonemes import audio_to_phonemes, load as load_wav2vec2
from pronunciation import compare, sound_patterns

app = FastAPI(title="Praatmaatje")

# Load Whisper once, when the server starts
whisper = WhisperModel("base", device="cpu", compute_type="int8")

# Load wav2vec2 at startup too, so the first report doesn't wait for it
load_wav2vec2()

# Words Whisper should expect in each situation
WHISPER_HINTS = {
    "huisarts": "Een telefoongesprek met de doktersassistente van de huisarts. "
                "Afspraak maken, koorts, hoesten, klachten, twee dagen, vandaag, morgen.",
    "gemeente": "Een gesprek bij de balie van de gemeente. "
                "Verhuisd, nieuw adres, inschrijven, paspoort, huurcontract, afspraak.",
    "sollicitatie": "Een sollicitatiegesprek. "
                    "Ervaring, werken, team, sterke punten, beschikbaar, volgende maand.",
}

# Dutch voices the page may ask for
VOICES = {"nl-NL-FennaNeural", "nl-NL-ColetteNeural"}

class SpeakRequest(BaseModel):
    text: str
    voice: str = "nl-NL-FennaNeural"

class ReplyRequest(BaseModel):
    scenario: str = "huisarts"
    level: str = "A2"
    name: str = ""
    history: list[dict]

@app.get("/api/health")
def health():
    """A simple check that the server is running."""
    return {"status": "ok"}

@app.post("/api/transcribe")
def transcribe(audio: UploadFile = File(...), scenario: str = Form("huisarts"),
             context: str = Form(""), name: str = Form("")):
    """Receive a recording from the browser and return what Whisper heard."""
    data = audio.file.read()                                  # the recording, in memory only
    samples = decode_audio(io.BytesIO(data), sampling_rate=16000)
    # The situation words plus what the assistant just said give Whisper context
    hint = WHISPER_HINTS.get(scenario, WHISPER_HINTS["huisarts"]) + " " + context[:300]
    if name:
        hint = f"Mijn naam is {name[:40]}. " + hint
    segments, info = whisper.transcribe(samples, language="nl", beam_size=5,
                                        vad_filter=True, initial_prompt=hint)
    text = " ".join(segment.text for segment in segments).strip()
    return {"text": text}

@app.post("/api/reply")
async def reply(request: ReplyRequest):
    """Get the AI partner's next line and the grammar feedback on the learner's last line."""
    history = [{"role": m["role"], "content": str(m["content"])[:1000]}
               for m in request.history[-20:] if m.get("role") in ("user", "assistant")]
    text, corrections, cost = await get_reply(history, request.scenario, request.level, request.name[:40])
    return {"reply": text, "corrections": corrections, "cost": cost}

@app.post("/api/speak")
async def speak(request: SpeakRequest):
    """Turn the assistant's Dutch text into speech (MP3) for the browser to play."""
    voice = request.voice if request.voice in VOICES else "nl-NL-FennaNeural"
    mp3 = b""
    async for chunk in edge_tts.Communicate(request.text[:500], voice).stream():
        if chunk["type"] == "audio":
            mp3 += chunk["data"]
    return Response(content=mp3, media_type="audio/mpeg")

@app.post("/api/pronunciation")
def pronunciation(audio: List[UploadFile] = File(...), texts: str = Form(...)):
    """Analyse all recordings of a session once, at the end: which difficult sounds went wrong?"""
    sentences = json.loads(texts)
    all_mistakes, expected_total = [], 0
    for upload, sentence in list(zip(audio, sentences))[:20]:      # safety limit: 20 recordings
        samples = decode_audio(io.BytesIO(upload.file.read()), sampling_rate=16000)
        heard = audio_to_phonemes(samples)                          # what the learner really said
        mistakes, per = compare(sentence, heard)
        all_mistakes += mistakes
        expected_total += len(text_to_phonemes(sentence).replace("|", " ").split())
    score = 1 - len(all_mistakes) / expected_total if expected_total else None
    return {"score": score, "patterns": sound_patterns(all_mistakes)}

# Serve the web page (web/index.html) at the main address
app.mount("/", StaticFiles(directory="web", html=True), name="web")
