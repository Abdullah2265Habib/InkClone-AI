import os, time, json
from pathlib import Path
root = Path(r"C:\Users\Abdullah Habib\AppData\Local\Temp\inkclone-smoke-ia2xlfny")
os.environ["INKCLONE_STORAGE_DIR"] = str(root)
from app.core.config import Settings
from app.store.local_store import LocalStore
from app.handwriting.builder import build_handwriting_bank
store = LocalStore(root)
settings = Settings(storage_dir=root, ocr_engine="none", environment="test")
profile = store.get_profile("prf_7a85407a4ba04803b735")
pages = store.list_pages(profile["id"])
print("pages", len(pages), "lines", sum(len(p.get("lines") or []) for p in pages))
t0 = time.time()
def prog(v,s): print(f"  {v:.2f} {s} ({time.time()-t0:.1f}s)", flush=True)
bank, meta = build_handwriting_bank(store, profile, pages, settings, progress=prog)
print("done in", round(time.time()-t0,1), "s", meta["sample_count"], meta["coverage_percent"])
