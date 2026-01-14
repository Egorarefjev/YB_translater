from functools import lru_cache
from transformers import MarianMTModel, MarianTokenizer

MODELS = {
    ("en", "ru"): "Helsinki-NLP/opus-mt-en-ru",
    ("ru", "en"): "Helsinki-NLP/opus-mt-ru-en",
}

@lru_cache(maxsize=2)
def _load(pair):
    model_name = MODELS[pair]
    tok = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    return tok, model, model_name

def translate(text: str, source: str, target: str) -> str:
    pair = (source, target)
    tok, model, _ = _load(pair)

    batch = tok([text], return_tensors="pt", padding=True, truncation=True)
    gen = model.generate(**batch, max_new_tokens=128)
    out = tok.batch_decode(gen, skip_special_tokens=True)[0]
    return out.strip()
