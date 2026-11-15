import json, sys
from pathlib import Path
root = Path(r"C:\Users\Abdullah Habib\AppData\Local\Temp\inkclone-smoke-oqmv_v84")
pid = "prf_ef5f9ef5b0494abbbda2"
bank = json.loads((root/"profiles"/pid/"handwriting_bank.json").read_text(encoding="utf-8"))
from app.handwriting.synthesize import synthesize_document
text = ("The quick brown fox jumps over the lazy dog. Handwriting samples help InkClone learn letter shapes. Numbers 0123456789 and punctuation ,.;:!? are useful.")
model = synthesize_document(text=text, bank=bank, settings={"page_size":"A4","margin_mm":20,"line_spacing":1.0,"handwriting_scale":8.5,"ink_color":"#1f3a6e","paper_style":"ruled","seed":7,"max_pages":30,"timeout_seconds":180})
page = model.pages[0]
print("page", page.width, page.height, "glyphs", len(page.glyphs), "rules", len(page.rules))
worst = []
for g in page.glyphs:
    ys = [p[1] for sp in g.subpaths for p in sp] if g.subpaths else [0, g.placeholder_height]
    xs = [p[0] for sp in g.subpaths for p in sp] if g.subpaths else [0, g.placeholder_width]
    top = g.y + min(ys)*g.scale
    bottom = g.y + max(ys)*g.scale
    left = g.x + min(xs)*g.scale
    right = g.x + max(xs)*g.scale
    worst.append((top, bottom, left, right, g.label, g.source, g.y, min(ys), max(ys)))
worst.sort()
print("topmost:")
for w in worst[:5]: print([round(v,1) if isinstance(v,float) else v for v in w])
print("lowest:")
for w in worst[-3:]: print([round(v,1) if isinstance(v,float) else v for v in w])
print("leftmost:")
for w in sorted(worst, key=lambda t:t[2])[:3]: print([round(v,1) if isinstance(v,float) else v for v in w])
print("rightmost:")
for w in sorted(worst, key=lambda t:-t[3])[:3]: print([round(v,1) if isinstance(v,float) else v for v in w])
