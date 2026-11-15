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
     a held-out part of them measures real accuracy.
4. **Letters for generation** – letters are cut from confidently read words at the
   model's CTC alignment boundaries. Letters never found in your pages are drawn from
   Palace Script adjusted to your slant and pen width (counted as fallbacks).
5. **Generate** – type text, preview, export SVG/PDF.

Adding or removing documents (or correcting words) marks the profile for retraining.
Uploads retrain automatically; the new model version replaces the previous one, which is
deleted.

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

Training presets (4-core laptop CPU): `fast` ≈ 10 min, `balanced` ≈ 25–35 min,
`best` ≈ 45–60 min. Set `INKCLONE_TRAINING_PRESET` in `.env`.

## Privacy

`dataset/`, `storage/` (profiles, trained models, generated documents) and model weight
files are git-ignored. Nothing is uploaded anywhere.

## Limitations

- The recognizer is trained without hand-made labels at first, so readings of rare
  words, symbols and equations are less reliable; checking ~50–100 words on the Model
  check page and retraining improves it noticeably.
- Generation composes your real letters; it does not synthesize new stroke shapes with a
  neural generator.
- The optional TrOCR teacher (`INKCLONE_OCR_ENGINE=trocr`) is ~4 s per line on CPU.

`backend/app/ml/resources/english_words.txt` is derived from wordfreq (CC BY-SA 4.0); see
`ATTRIBUTION.md` there.
