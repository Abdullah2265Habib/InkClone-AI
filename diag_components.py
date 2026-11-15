import cv2, numpy as np
img = cv2.imread('inspect_page_1.png', cv2.IMREAD_GRAYSCALE)
from app.pdf_processing.preprocess import preprocess_page
res = preprocess_page(img)
mask = res.mask
# examine line region y=140..215 x=40..520
crop = mask[140:215, 40:520]
count, labels, stats, _ = cv2.connectedComponentsWithStats(crop, 8)
hs=[]
for i in range(1,count):
    x,y,w,h,a = stats[i]
    if a>5: hs.append((w,h,a))
hs.sort(key=lambda t:t[1])
print(hs)
