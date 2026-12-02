import re
import unicodedata

def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.translate(str.maketrans({"\u00ad": "", "\u00a0": " ", "\ufb01": "fi", "\ufb02": "fl"}))
    text = re.sub(r"[^\S\n]+", " ", text)
    return " ".join(line.strip() for line in text.splitlines() if line.strip())
