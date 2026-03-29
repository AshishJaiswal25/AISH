# ANLI Round 2 — NLI Classification with DeBERTa-v3-large

Multi-class Natural Language Inference on the [Adversarial NLI (ANLI)](https://huggingface.co/datasets/facebook/anli) Round 2 dataset.
**Test accuracy: 69% | Macro F1: 0.688**

---

## Task

Given a **premise** and a **hypothesis**, classify the relationship as:

| Label | Meaning |
|---|---|
| `entailment` | The hypothesis logically follows from the premise |
| `neutral` | The hypothesis is neither supported nor contradicted |
| `contradiction` | The hypothesis contradicts the premise |

---

## Dataset — ANLI Round 2

| Split | Examples |
|---|---|
| `train_r2` | 45,460 |
| `dev_r2` | 1,000 |
| `test_r2` | 1,000 |

Labels are balanced (~1/3 each). ANLI is adversarially collected, meaning the examples are specifically designed to fool current NLI models — making it significantly harder than MNLI or SNLI.

---

## Model

**[MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)**

- Architecture: DeBERTa-v3-large (435M parameters)
- Pre-trained on: MNLI + FEVER-NLI + ANLI + Ling + WaNLI
- Fine-tuned on ANLI R2 with low learning rate (1e-6) to preserve existing NLI knowledge

Using a model pre-trained on NLI datasets is key here — it starts with strong NLI priors instead of learning from scratch on a small adversarial set.

---

## Results

### Test R2 (1,000 examples)

| Metric | Score |
|---|---|
| Accuracy | **0.690** |
| Macro F1 | **0.688** |
| Macro Precision | 0.689 |
| Macro Recall | 0.688 |

### Per-Class Performance (Test R2)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| entailment | 0.69 | 0.73 | 0.71 | 334 |
| neutral | 0.66 | 0.68 | 0.67 | 333 |
| contradiction | 0.72 | 0.65 | 0.68 | 333 |

### Model Comparison

| Model | Test Accuracy | Macro F1 | Params |
|---|---|---|---|
| DeBERTa-base (from scratch) | 46.3% | 0.462 | 139M |
| **DeBERTa-v3-large (NLI pre-trained)** | **69.0%** | **0.688** | 435M |

---

## Notebooks

| Notebook | Description |
|---|---|
| [DeBERTa-v3-large.ipynb](DeBERTa-v3-large.ipynb) | **Main notebook** — best model, full pipeline |
| [DeBERTa-base.ipynb](DeBERTa-base.ipynb) | Baseline — fine-tuning from a general pre-trained model |

Each notebook covers:
1. **EDA** — label distribution, premise/hypothesis length analysis, per-label length breakdown
2. **Tokenization** — DeBERTa-v3 tokenizer, sequence pair encoding
3. **Model loading** — with NaN/loss sanity checks
4. **Training** — HuggingFace Trainer with cosine LR schedule, early stopping
5. **Evaluation** — accuracy, F1, precision, recall, confusion matrices
6. **Error analysis** — misclassified examples with confidence scores and adversarial reasons
7. **Inference demo** — single-pair prediction function

---

## Setup

### Local (Jupyter)

```bash
pip install -r requirements.txt
jupyter notebook DeBERTa-v3-large.ipynb
```

> **Note:** Training requires a GPU. The notebooks were developed on Google Colab with an NVIDIA A100 (40GB). For inference only, a CPU is sufficient.

### Google Colab

Open [DeBERTa-v3-large.ipynb](DeBERTa-v3-large.ipynb) in Colab, switch to a GPU runtime (A100 recommended), and run all cells.

---

## Docker Deployment

The `app.py` file provides a **FastAPI REST API** for inference. It automatically downloads the model from HuggingFace Hub on first startup.

### Quick start

```bash
# Build the image
docker build -t nli-classifier .

# Run the API server
docker run -p 8000:8000 nli-classifier
```

The server starts on `http://localhost:8000`. First startup takes ~2–3 minutes while the model downloads (~870 MB).

### Using Docker Compose

```bash
docker compose up
```

### Using your fine-tuned model

If you have saved the fine-tuned weights locally:

```bash
docker run -p 8000:8000 \
  -v /path/to/your/saved_model:/app/model \
  -e MODEL_PATH=/app/model \
  nli-classifier
```

---

## API Reference

### `POST /predict`

Classify a single premise–hypothesis pair.

**Request:**
```json
{
  "premise": "The Eiffel Tower is located in Paris, France.",
  "hypothesis": "The Eiffel Tower is in Europe."
}
```

**Response:**
```json
{
  "label": "entailment",
  "confidence": 0.9494,
  "probabilities": {
    "entailment": 0.9494,
    "neutral": 0.0307,
    "contradiction": 0.0199
  }
}
```

### `POST /predict/batch`

Classify up to 64 pairs in a single request.

**Request:**
```json
{
  "pairs": [
    {"premise": "...", "hypothesis": "..."},
    {"premise": "...", "hypothesis": "..."}
  ]
}
```

### `GET /health`

```json
{"status": "ok", "device": "cuda"}
```

### `GET /`

Returns model info and available labels.

---

### Example with curl

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"premise": "The Eiffel Tower is located in Paris, France.", "hypothesis": "The Eiffel Tower is in Tokyo."}' \
  | python3 -m json.tool
```

### Interactive docs

FastAPI auto-generates a Swagger UI at `http://localhost:8000/docs`.

---

## File Structure

```
.
├── DeBERTa-v3-large.ipynb   # Main notebook — best model (69% acc)
├── DeBERTa-base.ipynb       # Baseline notebook (46% acc)
├── app.py                   # FastAPI inference server
├── Dockerfile               # Docker image definition
├── docker-compose.yml       # Docker Compose deployment
├── requirements.txt         # Python dependencies
├── .gitignore
├── .dockerignore
└── README.md
```

---

## Key Design Decisions

**Why use a pre-trained NLI model?**
ANLI R2 is adversarially constructed and has only 45K training examples. Starting from a model that has already learned NLI reasoning on millions of examples (MNLI, FEVER, etc.) dramatically reduces the data requirement and avoids training instability.

**Why low learning rate (1e-6)?**
At 5e-6 the model overfits quickly on the adversarial examples and degrades. At 1e-6 it adapts to R2's distribution while retaining existing NLI knowledge.

**Why label smoothing (0.1)?**
Adversarial examples are inherently ambiguous — hard targets cause overconfident predictions. Label smoothing improves calibration.

**Why bf16?**
DeBERTa-v3-large uses disentangled attention which can produce NaN gradients with fp16. bf16 gives the same speed benefit with numerical stability.

---

## Environment

- Python 3.11
- PyTorch 2.10
- Transformers 4.x
- GPU: NVIDIA A100 40GB (training) / CPU (inference)
