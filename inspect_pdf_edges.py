import fitz, numpy as np, sys
path = sys.argv[1]
doc = fitz.open(path)
for page in doc:
    pix = page.get_pixmap(dpi=72, colorspace=fitz.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    corner = img[0,0].astype(np.int16)
    diff = np.abs(img.astype(np.int16)-corner).sum(axis=2)
    ink = diff > 45
    ys,xs = np.nonzero(ink)
    print('page size', pix.width, pix.height, 'ink count', ink.sum())
    print('bbox', xs.min(), ys.min(), xs.max(), ys.max())
    # column histogram near edges
    print('left cols', [(c, int(ink[:,c].sum())) for c in range(0,8)])
    print('right cols', [(c, int(ink[:,c].sum())) for c in range(pix.width-8,pix.width)])
    print('top rows', [(r, int(ink[r,:].sum())) for r in range(0,8)])
    print('bottom rows', [(r, int(ink[r,:].sum())) for r in range(pix.height-8,pix.height)])
