# Praatmaatje: Dutch Speaking Practice App

**An AI conversation partner that helps newcomers in the Netherlands practise speaking Dutch, with feedback on grammar and pronunciation.**

*Praatmaatje* is Dutch for "talking buddy".

TechPros Rotterdam, Deep Learning (AI) track, Cohort 8 · Final demo: 7 December 2026

**Try the interactive prototype:** https://dutch-speaking-app-demo.vercel.app (example conversation, no microphone needed)

---

## The problem

Many internationals in the Netherlands struggle to practise *speaking* Dutch:

- Native speakers often switch to English as soon as they hear an accent.
- Language classes are large, so each student gets only a few minutes of speaking time.
- Fear of making mistakes keeps people quiet, which slows down integration, job chances and exam success.

Reading and grammar apps are everywhere. A safe place to actually **talk** is not.

## The solution

A web app where the learner has a realistic spoken conversation in Dutch, such as calling the GP (huisarts), registering a new address at the municipality (gemeente), or a job interview (sollicitatie). The learner picks a level (A1, A2 or B1) and a situation, and an animated assistant starts talking.

The AI partner:

- **listens** to what the learner says,
- **replies out loud** in simple Dutch at the learner's level, staying in role,
- **never switches to English**,
- quietly **notes grammar mistakes** (a ✓ or ! next to each sentence), so the conversation is never interrupted,
- **analyses pronunciation** of difficult Dutch sounds such as *aa*, *ui*, *oe*, *eu*, *ij* and *uu*,
- shows everything in a **feedback report** at the end of the conversation.

## Who benefits

- **Expats, newcomers and internationals** living in the Netherlands
- People preparing for **inburgering** or **staatsexamen** speaking tests
- **International job seekers** who need Dutch at work

## Why I am building this

I moved to the Netherlands and am learning Dutch myself. I know how hard it is to find a safe space to practise speaking. This is the tool I wish I had, and it gives me hands-on experience with speech recognition, large language models and deep learning.

---

## How it works

```mermaid
flowchart LR
    A["Learner speaks Dutch<br/>(browser microphone)"] --> B["Speech to text<br/>(Whisper)"]
    B --> C["AI conversation partner<br/>(LLM: reply + grammar check)"]
    C --> D["Dutch voice + talking avatar<br/>(text to speech)"]
    D --> A
    C --> E["Feedback report"]
    A --> F["Pronunciation analysis<br/>(wav2vec2, end of session)"]
    F --> E
```

One conversation turn, in plain words:

1. The learner chooses a level and a situation, and the assistant greets them with a Dutch voice. Her mouth moves with the sound.
2. The learner clicks **Spreek** and answers out loud.
3. **Speech to text:** the recording goes to the server and Whisper turns it into text. Silence is removed first, and Whisper gets hints: typical words for this situation, what the assistant just said, and the learner's name.
4. **Conversation partner:** a language model replies in role, in simple Dutch at the chosen level, and separately lists grammar mistakes in a structured format.
5. **Voice:** the reply is spoken with a natural Dutch voice, and the next turn begins. If Whisper misheard, the learner can say the last sentence again.
6. **Report:** when the learner clicks **Gesprek afronden**, all recordings are analysed once by a second model (wav2vec2) that hears *which sounds* were actually said. The report shows grammar tips, a pronunciation score and the sounds to practise.

### Example

*Conversation (spoken):*

> **Assistant:** Huisartsenpraktijk De Linde, goedemorgen. Waarmee kan ik u helpen?
> **Learner:** Ik heb koorts sinds twee dagen, want ik wil een afspraak maken.
> **Assistant:** Dat is vervelend, Ankita. Sinds wanneer heeft u precies koorts?
> **Learner:** Nee, ik heb geen andere klachten. Alone koorts.

*Feedback report:*

> **You said:** want → **Correct:** dus. Use 'dus' (so) to show a result.
> **You said:** Alone → **Correct:** Alleen. This is an English word.
> **Sounds:** 85% correct. "aa" sounded like a short "a" in *afspraak*, *maken*.

---

## Key design decisions

| Decision | Why |
|---|---|
| **Feedback after the conversation, not during it** | Constant interruptions make learners nervous. The partner repeats the correct form naturally instead, like a patient native speaker would. |
| **"The AI labels, the code decides"** | The language model labels each correction (grammar, word choice, English word, spelling). Simple Python rules then remove spelling, spacing and punctuation-only corrections, which come from speech recognition rather than the learner. Code follows rules reliably; a language model does not always. |
| **Only correct the Dutch, never the facts** | The partner does not correct names, numbers or what the learner chose to say, and does not "fix" a word that only sounds like another word (that is a recognition error, not the learner's mistake). |
| **Two separate "ears"** | Whisper is good at understanding what the learner *meant*, so it can silently "fix" mispronunciations. A separate deep learning model (wav2vec2) is needed to hear what was actually *said*. |
| **Pronunciation scoring calibrated on native speech** | Differences that the model also "hears" in native Dutch speech are not counted as the learner's mistakes (see Results). |
| **Choices based on measurements** | Model settings were chosen by testing speed and accuracy, not by guessing. |
| **Cost shown per conversation** | The sidebar shows what each conversation costs, so running costs are visible from day one. |
| **Privacy by design** | See Privacy section below. |

---

## Results

### 1. Speech recognition: speed vs accuracy

Four Whisper settings were tested on the same Dutch recordings by a non-native speaker. WER (word error rate) is the share of words transcribed incorrectly.

| Model | Beam size | WER | Avg time per sentence |
|---|---|---|---|
| small | 5 | 16.3% | 7.0 s |
| small | 1 | 20.4% | 6.2 s |
| **base** | **5** | **16.3%** | **2.0 s** |
| base | 1 | 32.7% | 1.8 s |

**Chosen:** base model, beam size 5: the same accuracy as the larger model on this test set, 3.5 times faster on a laptop CPU. *Caveat: only 5 test sentences, one speaker.*

Further improvements: a silence filter (average transcription time 4.1 s → 2.8 s, no more invented text from silence), scenario word hints (*koorts* instead of *kort*), the previous assistant line as context (*zeker* instead of *zei ik er*), and the learner's name as a hint (*Ankita* instead of *En kita*).

### 2. Is the pronunciation model reliable for Dutch?

wav2vec2 (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`) is a multilingual phoneme model, not trained specifically on Dutch. To test it, 10 Dutch sentences full of difficult sounds were spoken by **native Dutch neural voices** and scored by the app (`src/check_model.py`). A native speaker should score close to 100%.

| | Native voice 1 (Fenna) | Native voice 2 (Colette) | Difficult sounds wrongly flagged |
|---|---|---|---|
| Before calibration | 73% | 72% | 43 |
| **After calibration** | **87%** | **90%** | **8** |

**Finding:** before calibration, native voices scored about the same as a learner, so the score could not tell them apart. The model consistently heard Dutch *ij* and *ui* as English-like "ai" and "ow", and mixed up long and short vowels. **Fix:** differences that native voices also produce are now accepted. A learner test conversation afterwards scored 85%.

*Limitations: neural voices are not real people, and calibration and test used the same sentences, so the "after" numbers are optimistic. Next step: recordings of real native speakers and a separate test set.*

### 3. Grammar feedback quality

| Change | Effect |
|---|---|
| Correction labels + code filter | Spelling, spacing and punctuation-only "mistakes" (caused by speech recognition) no longer appear |
| Rules: never correct names, facts or sound-alike words | In a test conversation, 3 real mistakes were caught (*want → dus*, *Alone → Alleen*, *van → voor een*) and a misheard word (*vandaf*) was correctly ignored |

### 4. Speed and cost

- **Response time:** about 6 seconds between finishing speaking and hearing the reply (2 to 3 s speech recognition, 1 to 2 s language model, about 2 s voice). Reducing this is on the roadmap.
- **Cost:** only the language model costs money; speech recognition and pronunciation run locally and the voice is free. Measured: about **$0.0003 to $0.0004 per turn**, so a full conversation of 5 to 8 turns costs **$0.001 to $0.003**.

---

## Privacy and responsible AI

- **Voice recordings are never stored:** audio stays in memory during the conversation, is analysed once for the report, and is then discarded.
- **Test recordings stay local:** the `data/` folder is excluded from GitHub.
- **No personal data requested:** the AI partner is instructed never to ask for a date of birth, address or BSN. The name field is optional.
- **API keys are kept out of the code** in a local `.env` file that is never uploaded.
- **Known limitations:** speech recognition sometimes mishears non-native speakers (the learner can then repeat the sentence). The Dutch voice uses an unofficial free service, fine for a prototype; a real product would use the official, paid Azure text-to-speech service (same voices).

---

## Tech stack

| Part | Tool |
|---|---|
| Web interface | HTML, CSS and JavaScript (browser microphone, animated SVG avatar) |
| Server | Python 3.12, FastAPI, uvicorn |
| Speech to text | Whisper (base model) via `faster-whisper`, running locally |
| Conversation partner | Gemini 3.1 Flash Lite via the Runware API, with structured JSON output |
| Text to speech | Microsoft Dutch neural voices (Fenna, Colette) via `edge-tts` |
| Pronunciation | wav2vec2 phoneme model (`transformers`, `torch`) + expected sounds from eSpeak (`phonemizer`) |
| Evaluation | `jiwer` for word error rate and sound alignment |

---

## Project structure

```
dutch-speaking-app/
├── README.md              This page
├── scenarios.md           The practice situations (GP, municipality, job interview)
├── requirements.txt       Python libraries the project needs
├── web/
│   └── index.html         ★ The app in the browser: level, situation, avatar, conversation, report
├── demo/
│   └── index.html         Scripted showcase for Vercel (no server needed)
├── data/                  Test recordings (local only, never uploaded)
└── src/
    ├── server.py          ★ The web server: transcribe, reply, voice, pronunciation, cost
    ├── partner.py         The AI partner: role, level rules, grammar check
    ├── pronunciation.py   Compares expected and heard sounds, finds patterns to practise
    ├── phonemes.py        wav2vec2: turns audio into the sounds that were actually said
    ├── g2p.py             Turns Dutch text into the sounds that are expected
    ├── check_model.py     Model check: native Dutch voices through the pronunciation scoring
    ├── voice_chat.py      Earlier terminal version of the full conversation loop
    ├── chat_feedback.py   Typed version with grammar feedback and correction filter
    ├── speak.py           Dutch text to speech
    ├── config.py          Which language model is used
    ├── evaluate_wer.py    Measures speech recognition accuracy
    ├── speed_test.py      Compares Whisper settings on speed and accuracy
    └── test_*.py, ...     Small experiments (microphone, voices, models)
```

---

## Roadmap

- [x] Speech to text with Whisper, accuracy measured (WER)
- [x] AI conversation partner with memory, staying in role, at A1, A2 or B1
- [x] Grammar feedback in structured format, filtered by code
- [x] Dutch voice output with a talking avatar
- [x] Web interface with three situations
- [x] Pronunciation analysis with wav2vec2, calibrated on native speech
- [x] Cost per conversation
- [ ] Test the pronunciation model with real native speakers and a separate test set
- [ ] Testing with real learners
- [ ] Faster replies (streaming, GPU) and online hosting
- [ ] More situations

---

## Run it yourself

Requires Python 3.11+, a microphone, a modern browser (Edge or Chrome) and a Runware API key.

```bash
git clone https://github.com/ankitasinhadu-ctrl/dutch-speaking-app.git
cd dutch-speaking-app
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
echo "RUNWARE_API_KEY=your_key_here" > .env
uvicorn server:app --app-dir src
```

Then open http://127.0.0.1:8000 in your browser. The first start downloads the speech models, which takes a few minutes.

---

## About

Built by **Ankita Sinha** as part of the TechPros Rotterdam Deep Learning (AI) program.

[LinkedIn](https://linkedin.com/in/ankita-sinha-586a5118) · [GitHub](https://github.com/ankitasinhadu-ctrl)
