"""
FastAPI inference server for ANLI NLI classification.

Usage:
    uvicorn app:app --host 0.0.0.0 --port 8000

Environment variables:
    MODEL_PATH  — HuggingFace model ID or local directory (default: MoritzLaurer pre-trained)
    MAX_LENGTH  — tokenizer max length (default: 256)
"""

import os
import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
)
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "256"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = None
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model
    logger.info(f"Loading model from: {MODEL_PATH}")
    logger.info(f"Using device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model = model.to(device)
    model.eval()
    logger.info(
        f"Model loaded — {sum(p.numel() for p in model.parameters()):,} params, "
        f"{model.config.num_labels} labels"
    )
    yield
    # cleanup (nothing needed)


app = FastAPI(
    title="ANLI NLI Classifier",
    description="3-way Natural Language Inference: entailment / neutral / contradiction",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class PredictRequest(BaseModel):
    premise: str
    hypothesis: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "premise": "The Eiffel Tower is located in Paris, France.",
                    "hypothesis": "The Eiffel Tower is in Europe.",
                }
            ]
        }
    }


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class BatchPredictRequest(BaseModel):
    pairs: list[PredictRequest]


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.get("/", summary="Model info")
def root():
    return {
        "model": MODEL_PATH,
        "task": "NLI — 3-way classification",
        "labels": list(model.config.id2label.values()) if model else [],
        "device": str(device),
        "max_length": MAX_LENGTH,
    }


@app.get("/health", summary="Health check")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "device": str(device)}


@app.post("/predict", response_model=PredictResponse, summary="Single pair prediction")
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    inputs = tokenizer(
        request.premise,
        request.hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=-1).cpu().squeeze().tolist()
    pred_idx = int(torch.argmax(logits).item())
    id2label = model.config.id2label

    return PredictResponse(
        label=id2label[pred_idx],
        confidence=round(probs[pred_idx], 4),
        probabilities={id2label[i]: round(p, 4) for i, p in enumerate(probs)},
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, summary="Batch prediction")
def predict_batch(request: BatchPredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if len(request.pairs) > 64:
        raise HTTPException(status_code=400, detail="Batch size must be <= 64")

    premises    = [p.premise    for p in request.pairs]
    hypotheses  = [p.hypothesis for p in request.pairs]

    inputs = tokenizer(
        premises,
        hypotheses,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs_all = torch.softmax(logits, dim=-1).cpu()
    pred_idxs = torch.argmax(logits, dim=-1).cpu().tolist()
    id2label  = model.config.id2label

    results = []
    for i, pred_idx in enumerate(pred_idxs):
        probs = probs_all[i].tolist()
        results.append(
            PredictResponse(
                label=id2label[pred_idx],
                confidence=round(probs[pred_idx], 4),
                probabilities={id2label[j]: round(p, 4) for j, p in enumerate(probs)},
            )
        )

    return BatchPredictResponse(results=results)
