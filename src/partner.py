import json
import re
from dotenv import load_dotenv
from runware import Runware
from config import LLM_MODEL
from chat_feedback import RESPONSE_SCHEMA, keep_correction  # reuse the JSON structure and filter

load_dotenv()  # reads RUNWARE_API_KEY from the .env file

# The three situations; the openings match the ones in web/index.html
SCENARIOS = {
    "huisarts": {
        "role": "a receptionist (doktersassistente) at huisartsenpraktijk De Linde",
        "goal": "explain a health complaint and make an appointment with the GP",
        "opening": "Huisartsenpraktijk De Linde, goedemorgen. Waarmee kan ik u helpen?",
    },
    "gemeente": {
        "role": "a desk employee (baliemedewerker) at Gemeente Rotterdam",
        "goal": "report a move to a new address and book an appointment to register it",
        "opening": "Gemeente Rotterdam, goedemiddag. Waarmee kan ik u helpen?",
    },
    "sollicitatie": {
        "role": "a friendly recruiter at a company in Rotterdam",
        "goal": "a short job interview: introduction, experience, motivation and availability",
        "opening": "Goedemiddag, welkom! Fijn dat u er bent. Kunt u iets over uzelf vertellen?",
    },
}

LEVELS = {
    "A1": "very simple Dutch at A1 level: sentences of 3 to 6 words, only the most common words",
    "A2": "simple Dutch at A2 level: short sentences and everyday words",
    "B1": "clear Dutch at B1 level: normal everyday sentences",
}

def build_prompt(scenario, level, name=""):
    """Write the instructions for the AI partner, for this situation and level."""
    s = SCENARIOS.get(scenario, SCENARIOS["huisarts"])
    language = LEVELS.get(level, LEVELS["A2"])
    if name:
        name_rule = f"- The learner's first name is {name}. You may use it. Never ask for it and never correct it."
    else:
        name_rule = "- If you need the learner's name, ask only for the first name."
    return f"""You are {s['role']} in the Netherlands.
You help a Dutch learner practise a spoken conversation. The learner's goal: {s['goal']}.
You already greeted the learner with: "{s['opening']}"

Rules for your reply:
- Always reply in {language}, maximum two short sentences.
- Never switch to English, even if the learner uses English.
 {name_rule}
- Stay in your role and guide the conversation towards the goal.
- If the learner made a mistake, naturally use the correct form in your reply, without pointing out the mistake.
- Never ask for a date of birth, BSN or other personal details. A first name is enough.
- The learner's message comes from speech recognition and can contain recognition errors. If part of it does not make sense in this conversation, politely ask the learner to repeat it (for example "Sorry, kunt u dat herhalen?").

Rules for corrections:
- Check only the learner's latest message.
- Note grammar mistakes, wrong word choices and English words.
- Give each correction a type: "grammar", "word choice", "English word" or "spelling". Use "spelling" for spelling mistakes, for words that are wrongly split or joined, and for anything that looks like a speech recognition error.
- Never correct names of people or places.
- Only correct the Dutch language. Never correct facts, numbers, units or what the learner chose to say.
- Never replace a word with a different word that only sounds similar; that is a speech recognition error, not the learner's mistake.
- Do not correct words that make no sense in the conversation; they are probably speech recognition errors, not the learner's mistakes.
- Only correct real mistakes. If the sentence is correct Dutch, do not correct it, even if you would say it differently.
- Report each mistake only once.
- If there are no mistakes, return an empty list.
"""
def only_letters(text):
    """Lowercase text with punctuation and spaces removed, to compare two versions."""
    return re.sub(r"[^\w]", "", text.lower())

async def get_reply(history, scenario, level, name=""):
    """Send the conversation so far to the LLM; return its reply and the real mistakes."""
    async with Runware() as client:
        results = await client.run({
            "model": LLM_MODEL,
            "outputFormat": "JSON",
            "includeCost": True,
            "jsonSchema": RESPONSE_SCHEMA,
            "settings": {
                "systemPrompt":build_prompt(scenario, level, name),
                "thinkingLevel": "minimal",
                "maxTokens": 400,
            },
            "messages": history,
        })
    data = json.loads(results[0]["text"])
    corrections = [
        c for c in data["corrections"]
        if keep_correction(c) and only_letters(c["original"]) != only_letters(c["correct"])
    ]
    cost = results[0].get("cost") or 0
    return data["reply"], corrections, cost
