import fitz, glob, os
for p in sorted(glob.glob('dataset/*.pdf')):
    try:
        d = fitz.open(p)
        text_pages = sum(1 for pg in d if pg.get_text().strip())
        imgs = sum(len(pg.get_images(full=True)) for pg in d)
        chars = sum(len(pg.get_text()) for pg in d)
        print(f"{os.path.basename(p)[:42]:44s} pages={d.page_count:2d} text_pages={text_pages:2d} chars={chars:6d} imgs={imgs:3d} size={d[0].rect}")
    except Exception as e:
        print(p, 'ERR', e)
