"""Model check (mentor question): does wav2vec2 hear Dutch sounds correctly?

Idea: native Dutch voices (Microsoft neural voices) say sentences with difficult sounds.
A native speaker should get (almost) no mistakes. Every "mistake" found here is
a weakness of the model or of the expected sounds, not of a learner.
Limitation: these are computer voices, not real people. Next step: a few recordings
of real native speakers.
"""
import asyncio
import io
from collections import Counter

import edge_tts
from faster_whisper import decode_audio

from g2p import text_to_phonemes
from phonemes import audio_to_phonemes
from pronunciation import FOCUS, compare

SENTENCES = [
    "Ik wil graag een afspraak maken.",               # aa
    "Ik heb al twee dagen koorts.",                    # aa, oo
    "Ik ben verhuisd naar een nieuw adres.",           # ui, aa
    "Ik moet veel hoesten en mijn keel doet pijn.",    # oe, ij
    "Het is een mooie dag buiten.",                    # ui
    "Ik heb een leuke buurman.",                       # eu, uu
    "De bus komt om negen uur.",                       # uu
    "Ik kan volgende maand beginnen.",                 # aa
    "Mijn huis is dichtbij het station.",              # ij, ui
    "Ik zoek een nieuwe baan in de zorg.",             # oe, aa
]
VOICES = ["nl-NL-FennaNeural", "nl-NL-ColetteNeural"]   # Maarten removed: no audio received from the service


async def native_audio(text, voice):
    """Let a native Dutch computer voice say the sentence; return 16 kHz audio."""
    mp3 = b""
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            mp3 += chunk["data"]
    return decode_audio(io.BytesIO(mp3), sampling_rate=16000)


def main():
    for voice in VOICES:
        print(f"\n=== {voice} ===")
        mistakes_all, expected_total = [], 0
        for sentence in SENTENCES:
            audio = asyncio.run(native_audio(sentence, voice))
            heard = audio_to_phonemes(audio)
            mistakes, per = compare(sentence, heard)
            mistakes_all += mistakes
            expected_total += len(text_to_phonemes(sentence).replace("|", " ").split())
            flagged = ", ".join(f"{m['word']} ({m['expected']}->{m['heard']})" for m in mistakes) or "-"
            print(f"PER {per:5.1%}  {sentence}  |  flagged: {flagged}")

        score = 1 - len(mistakes_all) / expected_total
        print(f"\nSounds correct for this native voice: {score:.0%}")
        focus = Counter(FOCUS[m["expected"]] for m in mistakes_all if m["expected"] in FOCUS)
        print("Difficult Dutch sounds wrongly flagged:", dict(focus) or "none")


if __name__ == "__main__":
    main()
