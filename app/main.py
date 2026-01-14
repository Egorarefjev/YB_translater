from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.translate_transformers import translate

app = FastAPI()

class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    source: str = Field(pattern="^(en|ru)$")
    target: str = Field(pattern="^(en|ru)$")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/translate")
def translate_route(req: TranslateRequest):
    if req.source == req.target:
        raise HTTPException(status_code=400, detail="source and target must differ")

    out = translate(req.text, req.source, req.target)
    return {
        "translation": out,
        "source": req.source,
        "target": req.target,
        "model": "Helsinki-NLP/opus-mt"
    }
