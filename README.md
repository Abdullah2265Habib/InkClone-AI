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
   - verified glyphs from an **Alphabet sheet** (below) are used as high-weight letter
     labels, so characters the model would otherwise guess are learned directly.
4. **Letters for generation** – letters are cut from confidently read words at the
   model's CTC alignment boundaries. Letters never found in your pages are drawn from
   Palace Script adjusted to your slant and pen width (counted as fallbacks).
5. **Generate** – type text, preview, export SVG/PDF.

Adding or removing documents (or correcting words) marks the profile for retraining.
Uploads retrain automatically; the new model version replaces the previous one, which is
deleted.

## Alphabet sheet

`/profiles/<id>/alphabet` is the most reliable way to teach every character. Write the
62 characters `a–z A–Z 0–9` in that exact order, **one character per separate word**
(three rows — lowercase, uppercase, digits — is the most robust layout), and upload one
PDF. Glyphs are found with the normal page pipeline, matched to the sequence
line-by-line, and shown for review.

- A row whose glyph count matches its expected group is labelled automatically.
  Anything ambiguous is marked **Check** and is not used until you verify it.
- You can retype a character, verify/unverify a glyph, delete a stray detection, or
  confirm all labelled glyphs.
- Confirmed glyphs become high-weight recognizer labels and verified glyphs for
  handwriting generation; training is allowed even with no ordinary PDFs.

The alphabet sheet is optional but strongly recommended: without it, rare letters,
capitals and digits are learned only from words the model could already read or that
you checked.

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
- An alphabet sheet only helps when characters are separated and written in the
  required order. If a character is joined to its neighbour, missed, or replaced by a
  decoration, the affected glyphs are flagged on the review page instead of being
  silently mislabelled; correct or delete them before retraining.
- Generation composes your real letters; it does not synthesize new stroke shapes with a
  neural generator.
- The optional TrOCR teacher (`INKCLONE_OCR_ENGINE=trocr`) is ~4 s per line on CPU.

`backend/app/ml/resources/english_words.txt` is derived from wordfreq (CC BY-SA 4.0); see
`ATTRIBUTION.md` there.
