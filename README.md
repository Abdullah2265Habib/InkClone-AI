# InkClone

Learn your handwriting from scanned PDFs, then write new text in it (SVG/PDF export).
Everything runs locally on CPU. Your PDFs and trained models never leave the machine.

## How it works

1. **Add documents** – PDFs you upload are saved to `dataset/<profile-folder>/`
   (created automatically). You can also copy PDFs into that folder and press
   **Sync folder**.
2. **Page analysis** – pages are rendered, bleed-through from the back of the sheet is
   removed (hysteresis ink filter), and words are segmented by clustering ink
   components into lines (`backend/app/pdf_processing/layout.py`).
3. **Personal model** – a CRNN + CTC recognizer (`backend/app/ml/`) is trained **from
   scratch** for each profile:
   - pre-trained on synthetic words rendered with **Palace Script** (de-slanted and
     re-inked as ballpoint strokes, because the writer's hand resembles Palace Script with
     less italic) plus other installed handwriting fonts;
   - then self-trained on the writer's own pages: a reading becomes a training label only
     when the CTC likelihood supports a dictionary word with a clear margin;
   - words you confirm or correct on the **Model check** page are used as true labels and
     a held-out part of them measures real accuracy;
   - when an **Alphabet sheet** (below) is uploaded, the model learns your letters
     *first*: every verified sample on its own, plus thousands of practice words composed
     from your samples at their true size and height on the line
     (`backend/app/ml/compose.py`). Only then does it pre-train on fonts and read your
     pages, so words are recognized from letters it already knows.
4. **Letters for generation** – letters are cut from confidently read words at the
   model's CTC alignment boundaries. Letters never found in your pages are drawn from
   Palace Script adjusted to your slant and pen width (counted as fallbacks).
5. **Generate** – type text, preview, export SVG/PDF.

Adding or removing documents (or correcting words) marks the profile for retraining.
Uploads retrain automatically; the new model version replaces the previous one, which is
deleted.

## Alphabet sheet

`/profiles/<id>/alphabet` is the most reliable way to teach every character. Write
**one row per character**, about **10 samples per row**, in this order (87 rows, usually
5–7 pages, uploaded as one PDF):

```
a–z, A–Z, 0–9, then  . , ; : ! ? ' " - ( ) & / @ + % = * < > [ ] # $ _
```

```
a a a a a a a a a a
b b b b b b b b b b
...
```

The uploaded PDF is saved in `dataset/<profile-folder>/alphabet/`, separate from your
writing PDFs (**Sync folder** ignores it). Sheets uploaded by older versions are moved
there on startup.

Leave a blank line between rows and a letter-sized space between samples. You may stop
after the digits (62 rows); special characters are then learned from fonts only.

- Rows are found with a dedicated detector (`backend/app/pdf_processing/glyph_rows.py`)
  that keeps rows of tiny marks such as `.` or `-` instead of merging them into a
  neighbouring row.
- When the number of rows matches (87, or 62 without special characters) every sample is
  labelled and confirmed automatically. Otherwise every row is labelled in order and
  marked **Check**: find the first row whose pictures show a different character and use
  **This row is…** with *shift the rows below* (or delete a stray row). One fix realigns
  the rest.
- You can also relabel or delete a single sample, verify a whole row, or confirm all.
- Confirmed samples train the recognizer (letters first, as lone glyphs and composed
  words) and become verified glyphs for handwriting generation; training is allowed even
  with no ordinary PDFs.

The earlier one-sample sheet (`a–z A–Z 0–9` once, as separate words) is still recognised.

## Model check page

`/profiles/<id>/model` shows, for every detected word, the crop from your scan, the
model's reading, and each letter crop with the letter the model assigned. Filter by
uncertain / wrong / checked, mark readings right, or type the correct word. The
**Letters** tab shows the glyphs the generator will use for each character.

## Setup

```bash
python -m venv venv
venv/Scripts/pip install -r backend/requirements.txt -r backend/requirements-ocr.txt
cd frontend && npm install && npm run build && cd ..
venv/Scripts/python -m uvicorn app.main:app --app-dir backend --port 8000
```

Import existing PDFs from `./dataset` and train without the web UI:

```bash
venv/Scripts/python scripts/import_dataset.py --name "My handwriting" --train --preset balanced
```

Training presets (4-core laptop CPU): `fast` ≈ 5 min, `balanced` ≈ 15 min,
`best` ≈ 30 min, plus a one-time TrOCR pass of ≈ 12 min for new pages. Set
`INKCLONE_TRAINING_PRESET` in `.env`.

## Speed: all CPU cores or a GPU

Training uses every logical CPU core by default. If PyTorch can see a GPU it is
used automatically (`INKCLONE_TRAINING_DEVICE=auto`), for both the personal model and
the TrOCR teacher. The sidebar shows which device is in use. PyTorch must be the
GPU build for your card:

| GPU | Install into the venv |
| --- | --- |
| NVIDIA (Windows/Linux) | `venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| AMD on Linux (ROCm) | `pip install torch --index-url https://download.pytorch.org/whl/rocm6.1` |
| AMD / Intel on Windows | `pip install torch-directml` (DirectML; it pins its own torch version) |
| Apple Silicon | the default macOS `torch` wheel already supports MPS |

Force a device with `INKCLONE_TRAINING_DEVICE=cpu|cuda|directml|mps`, or limit CPU
threads with `INKCLONE_TRAINING_THREADS`.

## Privacy

`dataset/`, `storage/` (profiles, trained models, generated documents) and model weight
files are git-ignored. Nothing is uploaded anywhere.

## Limitations

- The recognizer is trained without hand-made labels at first, so readings of rare
  words, symbols and equations are less reliable; checking ~50–100 words on the Model
  check page and retraining improves it noticeably.
- An alphabet sheet only helps when samples are separated and rows are written in the
  required order. Joined samples are flagged as odd shapes, and a missed or split row
  stops automatic confirmation instead of silently mislabelling every row after it;
  fix it with one "This row is…" correction before retraining.
- Generation composes your real letters; it does not synthesize new stroke shapes with a
  neural generator.
- The optional TrOCR teacher (`INKCLONE_OCR_ENGINE=trocr`) is ~4 s per line on CPU.

`backend/app/ml/resources/english_words.txt` is derived from wordfreq (CC BY-SA 4.0); see
`ATTRIBUTION.md` there.
