import os
from functools import lru_cache
import ctranslate2
import sentencepiece as spm
from huggingface_hub import snapshot_download

MODELS = {
    ("en", "ru"): "Helsinki-NLP/opus-mt-en-ru",
    ("ru", "en"): "Helsinki-NLP/opus-mt-ru-en",
}

MODELS_DIR = os.environ.get("MODELS_DIR", "/opt/yb-translater/models")


def _model_local_dir(model_name: str) -> str:
    return os.path.join(MODELS_DIR, model_name.replace("/", "__"))


def _ensure_model_downloaded(model_name: str) -> str:
    """
    Скачиваем артефакты модели в MODELS_DIR.
    Важно: нам нужен sentencepiece.model и исходники, чтобы затем использовать конвертацию в CT2.
    На первом шаге мы скачиваем; конвертацию добавим следующим шагом отдельной командой.
    """
    local_dir = _model_local_dir(model_name)
    os.makedirs(local_dir, exist_ok=True)

    # скачиваем snapshot в отдельную папку, затем будем использовать локальные файлы
    snapshot_download(
        repo_id=model_name,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    return local_dir


@lru_cache(maxsize=2)
def _load(pair):
    model_name = MODELS[pair]
    local_dir = _ensure_model_downloaded(model_name)

    # На этом этапе ожидаем, что CT2 модель уже сконвертирована в local_dir/ct2
    ct2_dir = os.path.join(local_dir, "ct2")

    sp = spm.SentencePieceProcessor()
    sp.load(os.path.join(local_dir, "sentencepiece.bpe.model"))

    translator = ctranslate2.Translator(ct2_dir, device="cpu")
    return translator, sp, model_name


def translate(text: str, source: str, target: str) -> str:
    translator, sp, _ = _load((source, target))
    tokens = sp.encode(text.strip(), out_type=str)
    result = translator.translate_batch([tokens], beam_size=4, max_decoding_length=128)[0]
    out_tokens = result.hypotheses[0]
    return sp.decode(out_tokens).strip()
