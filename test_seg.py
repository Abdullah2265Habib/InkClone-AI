import cv2, numpy as np
from app.pdf_processing.preprocess import preprocess_page
from app.pdf_processing.segment import detect_lines
img = cv2.imread('inspect_page_1.png', cv2.IMREAD_GRAYSCALE)
res = preprocess_page(img)
print('ink ratio', res.ink_ratio, 'skew', res.skew_degrees, res.quality, 'ink_rgb', res.ink_rgb)
lines = detect_lines(res.mask)
print('lines', len(lines))
vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
for i, ln in enumerate(lines):
    x,y,w,h = ln.bbox
    cv2.rectangle(vis, (x,y), (x+w,y+h), (0,0,255), 2)
    cv2.line(vis, (x, int(ln.baseline)), (x+w, int(ln.baseline)), (0,180,0), 1)
    cv2.putText(vis, f'{i}:{len(ln.words)}w xh{ln.x_height:.0f}', (x, max(12,y-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,0,0), 1)
    for wd in ln.words:
        wx,wy,ww,wh = wd.bbox
        cv2.rectangle(vis, (wx,wy), (wx+ww,wy+wh), (255,120,0), 1)
print([(l.bbox, round(l.x_height,1), round(l.baseline,1), len(l.words)) for l in lines[:8]])
cv2.imwrite('inspect_segmentation.png', vis)
cv2.imwrite('inspect_mask.png', res.mask)
