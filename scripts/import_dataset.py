"""Import handwritten PDFs into a profile's dataset folder and (optionally) train.

Examples (from the repository root, with the backend venv active)::

    # Copy every PDF in ./dataset into dataset/<profile>/ and train
    python scripts/import_dataset.py --name "My handwriting" --train

    # Retrain an existing profile from scratch with the "best" preset
    python scripts/import_dataset.py --name "My handwriting" --no-import --train --preset best

PDFs and trained models stay on this machine (both folders are git-ignored).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    from app.context import get_context
    from app.services import profile_service, training_service

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--name", required=True, help="Profile name (created if missing)")
    parser.add_argument("--source", default=None, help="Folder with PDFs (default: ./dataset)")
    parser.add_argument("--move", action="store_true", help="Move instead of copy")
    parser.add_argument("--no-import", action="store_true", help="Skip importing PDFs")
    parser.add_argument("--process", action="store_true", help="Analyze new PDFs now")
    parser.add_argument("--train", action="store_true", help="Train the personal model now")
    parser.add_argument("--preset", default=None, choices=["fast", "balanced", "best"])
    args = parser.parse_args()

    ctx = get_context()
    profile = next((p for p in ctx.store.list_profiles() if p["name"] == args.name), None)
    if profile is None:
        profile = profile_service.create_profile(ctx, args.name)
        print(f"Created profile '{args.name}' ({profile['id']})")
    folder = training_service.ensure_dataset_folder(ctx, profile)
    target = ctx.storage.dataset_folder(folder)
    print(f"Dataset folder: {target}")

    if not args.no_import:
        source = Path(args.source).resolve() if args.source else ctx.storage.dataset_root
        copied = 0
        for pdf in sorted(source.glob("*.pdf")):
            dest = target / pdf.name
            if dest.exists():
                continue
            (shutil.move if args.move else shutil.copy2)(str(pdf), str(dest))
            copied += 1
        added = training_service.sync_dataset_folder(ctx, profile["id"])
        print(f"{'Moved' if args.move else 'Copied'} {copied} PDF(s); registered {len(added)}.")

    last = [""]

    def progress(value: float, stage: str) -> None:
        line = f"[{value * 100:5.1f}%] {stage}"
        if line != last[0]:
            last[0] = line
            print(line, flush=True)

    if args.process and not args.train:
        count = training_service.process_pending_documents(ctx, profile["id"], progress)
        print(f"Analyzed {count} PDF(s).")

    if args.train:
        preset = args.preset or ctx.settings.training_preset
        started = time.time()
        result = training_service._train_job(ctx, profile["id"], preset, progress)
        print(f"Done in {int(time.time() - started)}s: {result}")
    ctx.jobs.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
