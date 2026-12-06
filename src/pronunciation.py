import re
from collections import defaultdict
import jiwer
from g2p import text_to_phonemes

# Differences that are normal Dutch, not mistakes
ACCEPTED = {
    ("ɣ", "x"),               # voiceless g, common in the west
    ("v", "f"),               # v said like f, common in the west
    ("ʋ", "v"), ("ʋ", "w"),   # Dutch w has several accepted variants
    ("ɑ", "a"),               # very small vowel difference
    ("ɔː", "oː"),             # 'oo' before r
    ("d", "t"), ("b", "p"),   # ends of words are voiceless in Dutch
    ("k", "g"),               # k before b/d often sounds like g
    ("r", "ɹ"), ("r", "ʁ"), ("r", "ɾ"),  # many kinds of r are fine
        # Calibrated on native Dutch voices (check_model.py): the model also "hears" these in native speech
    ("aː", "ɑː"), ("aː", "a"),          # aa: model mixes up length and quality
    ("ɛɪ", "aɪ"), ("œy", "aɪ"), ("œy", "aʊ"),  # ij and ui: model hears English-like diphthongs
    ("u", "uː"), ("y", "yː"), ("øː", "ø"),     # oe, uu, eu: length only
    ("eː", "eɪ"), ("ɵ", "y"), ("ɛ", "ɪ"),
    ("ɔ", "ʊ"), ("ɔ", "oː"), ("ɑ", "ɔ"), ("ə", "ɛ"),
    ("s", "z"), ("s", "ʃ"),
}
IGNORE_MISSING = {"r", "ə", "t", "n"}

# The difficult Dutch sounds we give feedback on: phoneme -> spelling
FOCUS = {"œy": "ui", "u": "oe", "øː": "eu", "ɛɪ": "ij", "y": "uu", "aː": "aa"}

# How to describe what the learner said instead
HEARD_AS = {"aʊ": 'English "ow"', "ɔ": 'a short "o"', "oː": 'a long "o"',
            "a": 'a short "a"', "ʊ": 'a short "oe"', "aɪ": 'English "i" (as in "my")'}

def find_names(sentence):
    """Positions of words that look like names: capitalised, but not at the start of a sentence."""
    names = set()
    for i, m in enumerate(re.finditer(r"[^\W_]+", sentence)):
        before = sentence[:m.start()].rstrip()
        sentence_start = (before == "" or before[-1] in ".!?")
        if m.group()[0].isupper() and not sentence_start:
            names.add(i)
    return names

def compare(sentence, heard):
    """Compare expected and heard sounds for one sentence.
    Returns the list of real mistakes and the phoneme error rate (PER)."""
    word_phonemes = [w.split() for w in text_to_phonemes(sentence).split("|")]
    words = re.findall(r"[^\W_]+", sentence.lower())
    names = find_names(sentence)
    if len(words) != len(word_phonemes):          # safety net
        words = ["".join(p) for p in word_phonemes]
        names = set()

    expected, owner = [], []                       # owner = which word each sound belongs to
    for i, phones in enumerate(word_phonemes):
        expected += phones
        owner += [i] * len(phones)
    heard_list = heard.split()
    if not expected or not heard_list:             # nothing to compare
        return [], 0.0

    # Line up the two sound lists (Levenshtein alignment, via jiwer)
    result = jiwer.process_words(" ".join(expected), " ".join(heard_list))

    mistakes = []
    for chunk in result.alignments[0]:
        if chunk.type in ("equal", "insert"):
            continue
        for k in range(chunk.ref_start_idx, chunk.ref_end_idx):
            if owner[k] in names:                  # never judge names
                continue
            exp = expected[k]
            if chunk.type == "substitute":
                got = heard_list[chunk.hyp_start_idx + (k - chunk.ref_start_idx)]
                if (exp, got) in ACCEPTED:
                    continue
            else:                                  # "delete": sound missing
                got = None
                if exp in IGNORE_MISSING:
                    continue
            mistakes.append({"word": words[owner[k]], "expected": exp, "heard": got})

    per = len(mistakes) / len(expected)
    return mistakes, per

VOWEL_LETTERS = set("aeiouyɑɛəɪɔʊʏøœæɐɜɒʌ")

def sound_patterns(all_mistakes, min_count=2, top=3):
    """Group mistakes on the difficult sounds into patterns, most frequent first."""
    by_sound = defaultdict(list)
    for m in all_mistakes:
        # all focus sounds are vowels; a consonant "heard" instead means the alignment slipped
        if m["expected"] in FOCUS and m["heard"] and set(m["heard"]) & VOWEL_LETTERS and not any(ch.isdigit() for ch in m["heard"]):
            by_sound[m["expected"]].append(m)
    patterns = []
    for exp, ms in sorted(by_sound.items(), key=lambda item: -len(item[1])):
        if len(ms) < min_count:
            continue
        patterns.append({
            "ipa": exp,
            "spelling": FOCUS[exp],
            "heard": sorted({HEARD_AS.get(m["heard"], '"' + m["heard"] + '"') for m in ms}),
            "words": [m["word"] for m in ms],
        })
    return patterns[:top]

def summarise(all_mistakes, min_count=2, top=3):
    """Turn mistakes into a few plain-language tips about the difficult sounds."""
    return [f'"{p["spelling"]}" sounded like {" or ".join(p["heard"])} '
            f'({len(p["words"])} times: {", ".join(p["words"])})'
            for p in sound_patterns(all_mistakes, min_count, top)]
