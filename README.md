# OpenBook Embeddings

Image-based RAG over the Bishop *Pattern Recognition and Machine Learning* PDF.
Each page is rendered as a snapshot, embedded with a vision model, stored in Qdrant, and searched via natural language.

---

## Requirements

| Tool | Version |
|------|---------|
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | any recent |
| Python | 3.12 (managed by uv) |
| Qdrant | running at `http://10.0.10.65:6333` |

---

## Setup

```bash
# Clone / enter the project directory
cd openbook_embeddings

# Install all dependencies into a local .venv
uv sync
```

> All packages (Django, PyMuPDF, transformers, torch, qdrant-client, qwen-vl-utils, …) are declared in `pyproject.toml` and resolved by uv automatically.

---

## Run

```bash
uv run python manage.py runserver
```

Open **http://127.0.0.1:8000** in your browser.

---

## Usage — three steps in the UI

### 01 · Generate Snapshots

Click **Generate Snapshots**.  
Each page of the PDF is rendered at 150 DPI and saved to `snaps/page_NNNN.png`.  
A progress bar tracks rendering; thumbnails appear on completion.  
The Bishop book has 738 pages — this takes ~1–2 minutes.

> Snapshots are only generated once. The button changes to **Regenerate** if `snaps/` already contains files.

---

### 02 · Compute Embeddings

Pick a model from the dropdown:

| Model | Dim | Notes |
|-------|-----|-------|
| **SigLIP Base** `google/siglip-base-patch16-224` | 768 | Lightweight · fast |
| **SigLIP SO400M** `google/siglip-so400m-patch14-384` | 1152 | Large · best SigLIP quality |
| **SigLIP2 Base** `google/siglip2-base-patch16-224` | 768 | Improved SigLIP · fast |
| **SigLIP2 SO400M** `google/siglip2-so400m-patch16-384` | 1152 | Large · best overall quality |
| **Qwen2.5-VL 3B** `Qwen/Qwen2.5-VL-3B-Instruct` | 1280 | Vision-language model |

Click **Compute & Store Embeddings**.  
The model is downloaded from Hugging Face on first use, then each page image is embedded and upserted into the Qdrant collection `paragdulam_bishop_image_embeddings`.

> Switching models recreates the Qdrant collection with the new vector dimension automatically.

**Approximate runtimes on Apple Silicon (MPS):**

| Model | Time for 738 pages |
|-------|--------------------|
| SigLIP Base | ~8 min |
| SigLIP SO400M | ~20 min |
| Qwen2.5-VL 3B | ~45 min |

---

### 03 · Search

Type a natural language query and press **Enter** or click **Search**.  
Results show the top-N most similar pages with their similarity score.  
Click any result card to open the full-resolution snapshot.

**Example queries:**
- `Gaussian mixture models`
- `backpropagation in neural networks`
- `support vector machines kernel trick`
- `principal component analysis`
- `Hidden Markov Models`

> **Search model** should match the model used for embedding (the UI auto-syncs after Step 02).  
> SigLIP / SigLIP2 have a natively aligned image-text space and give the best search results.  
> Qwen2.5-VL text search is an approximation — image and text encoders are not jointly trained for retrieval.

---

## Project structure

```
openbook_embeddings/
├── manage.py
├── pyproject.toml
├── config/
│   ├── settings.py        # QDRANT_URL, PDF_PATH, SNAPS_DIR
│   └── urls.py
├── embeddings/
│   ├── views.py           # API endpoints + index view
│   ├── urls.py
│   ├── utils/
│   │   ├── pdf_processor.py      # PDF → PNG via PyMuPDF
│   │   ├── embedding_models.py   # SigLIP, SigLIP2, QwenVL wrappers
│   │   └── qdrant_helper.py      # collection management + search
│   └── templates/embeddings/index.html
├── snaps/                 # generated at runtime
└── Bishop-...pdf
```

---

## Configuration

Edit `config/settings.py` to change defaults:

```python
PDF_PATH        = BASE_DIR / 'Bishop-...pdf'   # path to the source PDF
SNAPS_DIR       = BASE_DIR / 'snaps'           # where page images are stored
QDRANT_URL      = 'http://10.0.10.65:6333'     # Qdrant instance
QDRANT_COLLECTION = 'paragdulam_bishop_image_embeddings'
```
