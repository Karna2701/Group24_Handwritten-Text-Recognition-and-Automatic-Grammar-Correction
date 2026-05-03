# Group 24 — Handwritten Text Recognition and Automatic Grammar Correction

An end-to-end pipeline that extracts text from handwritten images using OCR and applies automatic grammar correction. The project targets three grammatical word categories — **conjunctions**, **prepositions**, and **articles** — from a custom handwritten dataset.

---

## Pipeline Overview

```
Handwritten Images (con / prep / art)
              ↓
  OpenCV Preprocessing
  (grayscale → denoise → threshold → deskew)
              ↓
  Contour-based Region Detection
              ↓
  OCR Engine (Tesseract / EasyOCR / TrOCR)
              ↓
  Post-processing & Text Cleaning
              ↓
  Grammar Correction (Gramformer / T5 / TextBlob)
              ↓
  Results DataFrame + Export (CSV + plots)
```

---

## Repository Structure

```
.
├── handwritten_ocr_pipeline.ipynb   # Main notebook: full end-to-end pipeline
├── grammar.ipynb                    # Grammar correction experiments (Gramformer)
├── ocr_final.ipynb                  # Final OCR evaluation notebook
├── main.py                          # Tesseract OCR + Gramformer CLI script
├── ocr.py                           # EasyOCR + Streamlit web app
├── ui.py                            # Gramformer Streamlit UI demo
├── grammar_correction_demo.py       # Standalone grammar correction demo
├── ocr_pipeline_tesseract.py        # Tesseract preprocessing + contour pipeline
├── gramformer.py                    # Gramformer helper module
├── configs.py                       # EasyOCR reader initialization
├── requirements.txt                 # Python dependencies
├── sample_images/                   # Sample handwritten images for quick testing
└── output/                          # Pre-generated results (CSV + plots)
    ├── ocr_results.csv
    ├── trocr_results.csv
    ├── easyocr_results.csv
    ├── final_results.csv
    ├── word_frequency.png
    ├── ocr_success_rate.png
    └── qualitative_comparison.png
```

---

## Environment Setup

### Prerequisites

- Python 3.9 or higher
- Tesseract OCR installed on your system
- (Optional) A CUDA-capable GPU — all models fall back to CPU automatically

### Step 1 — Install Tesseract

**macOS:**
```bash
brew install tesseract
```

**Ubuntu / Debian:**
```bash
sudo apt-get install -y tesseract-ocr
```

**Windows:**
Download and install from https://github.com/UB-Mannheim/tesseract/wiki.
Default path: `C:\Program Files\Tesseract-OCR\tesseract.exe`

---

### Step 2 — Clone this repository

```bash
git clone https://github.com/Karna2701/Group24_Handwritten-Text-Recognition-and-Automatic-Grammar-Correction.git
cd Group24_Handwritten-Text-Recognition-and-Automatic-Grammar-Correction
```

---

### Step 3 — Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

---

### Step 4 — Install Python dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> **Note:** `gramformer` requires `torch` to already be installed. If you hit build errors, install PyTorch first from https://pytorch.org, then re-run `pip install -r requirements.txt`.

---

## Device / System Used

| | |
|---|---|
| **Hardware** | MacBook Pro (CPU — no GPU) |
| **OS** | macOS |
| **Python** | 3.11 |
| **Tesseract** | 5.x (installed via Homebrew) |

All models (`Gramformer`, `TrOCR`, `T5 GEC`) run on CPU by default (`use_gpu=False`). On a CUDA machine, the code auto-detects and uses the GPU. The notebook was also validated on Google Colab (free tier, CPU runtime).

---

## Dataset

The dataset contains handwritten sentence images categorized by grammatical type:

| Category | Filename Pattern | Example Files |
|----------|-----------------|---------------|
| Conjunction | `*con*.png` | `7con.png`, `24con.png` |
| Preposition | `prep *.png` | `prep 74.png`, `prep 3.png` |
| Article | `art 1 (N).png` | `art 1 (38).png` |

The full dataset is not included due to size. Place it at `dataset/dataset/` relative to the notebook before running.
A curated set of sample images is available in `sample_images/` for quick testing without the full dataset.

---

## Running the Code

### Option A — Main Jupyter Notebook (Recommended)

This is the primary deliverable. Open it in Jupyter or Google Colab and run all cells top to bottom.

```bash
jupyter notebook handwritten_ocr_pipeline.ipynb
```

The notebook executes the full pipeline in order:

1. Installs and imports all dependencies
2. Discovers all images in `dataset/dataset/` and infers category from filename
3. Applies 4-stage OpenCV preprocessing (grayscale → NL-means denoise → Otsu threshold → deskew)
4. Detects text regions via contour analysis
5. Runs Tesseract OCR on each extracted region
6. Post-processes text with a category-aware known-word filter
7. Applies grammar correction (TextBlob by default; T5/Gramformer as alternatives in later cells)
8. Exports results to `output/ocr_results.csv` and saves visualization plots

---

### Option B — CLI Script (single image, Tesseract + Gramformer)

```bash
python main.py
```

Edit the `cv2.imread(...)` path inside `main.py` to point to your target image.
Output: raw OCR text and Gramformer-corrected sentences printed to stdout.

---

### Option C — Grammar Correction Demo (no image required)

Tests Gramformer on a set of hardcoded grammatically incorrect sentences:

```bash
python grammar_correction_demo.py
```

---

### Option D — Streamlit Web App

Interactive browser-based interface using EasyOCR + Gramformer:

```bash
streamlit run ocr.py
```

Open `http://localhost:8501`, upload any JPG handwritten image, and the app extracts text and shows grammar corrections live.

---

## How Results Are Generated

### Full Pipeline (`handwritten_ocr_pipeline.ipynb`)

**1. Image discovery**
`glob` collects all PNGs from `dataset/dataset/`. Category is inferred from filename prefix: `con` → conjunction, `prep` → preposition, `art` → article.

**2. Preprocessing (4 stages)**
- `to_gray` — converts BGR image to grayscale
- `denoise` — Non-Local Means denoising (`h=15`); preserves edges better than Gaussian blur
- `binarize` — Otsu adaptive thresholding (automatic, no manual threshold needed)
- `deskew` — corrects image rotation using the minimum-area bounding rectangle of text blobs

**3. Region extraction**
The binary image is dilated with a horizontal kernel to group nearby characters into word/line blobs. Contours are extracted and sorted top-to-bottom, left-to-right. Regions smaller than 100 px² are discarded as noise.

**4. OCR**
Each region crop is passed to Tesseract (`--oem 1 --psm 6 -l eng`). Results from all regions are joined into a single string. Later notebook cells (33–38) explore EasyOCR and Microsoft TrOCR `large-handwritten` as alternate engines.

**5. Post-processing**
Extracted text is lower-cased, stripped of non-alphabetic characters, and filtered against a category-specific known-word dictionary (conjunctions / prepositions / articles) to suppress OCR artifacts.

**6. Grammar correction**
TextBlob's `.correct()` is the default (lightweight, no Java dependency). Drop-in alternatives also demonstrated:
- `prithivida/grammar_error_correcter_v1` (T5-based)
- Gramformer (transformer-based GEC model)

**7. Output**
Results are exported as `output/ocr_results.csv` with columns: `filename`, `category`, `raw_ocr`, `cleaned_ocr`, `corrected_text`. Word-frequency bar charts (per category) and qualitative side-by-side comparisons (original vs. preprocessed) are saved as PNGs in `output/`.

---

### Pre-generated Results

The `output/` folder contains results from a complete dataset run — no need to re-run the pipeline to inspect results:

| File | Description |
|------|-------------|
| `ocr_results.csv` | Tesseract + TextBlob pipeline output |
| `trocr_results.csv` | Microsoft TrOCR results |
| `easyocr_results.csv` | EasyOCR results |
| `final_results.csv` | Merged comparison across all OCR engines |
| `word_frequency.png` | Top extracted words per category (bar chart) |
| `ocr_success_rate.png` | OCR success rate by grammatical category |
| `qualitative_comparison.png` | Original vs. preprocessed image pairs |

---

## Team

**Group 24** — NLP Course Project
Krisha - goti@usc.edi
Maitrri - maitrric@usc.edu
Karna - karnajug@usc.edu
Arpit - asutariy@usc.edu
Agam - augupta@usc.edu
