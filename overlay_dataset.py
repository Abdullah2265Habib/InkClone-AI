import cv2, fitz
from app.core.config import get_settings
from app.pdf_processing.render import render_page
from app.pdf_processing.preprocess import preprocess_page
from app.pdf_processing.segment import detect_lines
from app.pdf_processing.pipeline import _stabilize_lines
s=get_settings()
doc=fitz.open(r"dataset/23F-3061 PDC assignment 3.pdf")
r=render_page(doc,0,s.render_dpi,s.max_page_pixels); doc.close()
pre=preprocess_page(r.gray,r.rgb)
lines=_stabilize_lines(pre.mask, detect_lines(pre.mask, s.line_detection_sensitivity))
vis=cv2.cvtColor(r.rgb, cv2.COLOR_RGB2BGR)
for i,l in enumerate(lines):
    x,y,w,h=l.bbox
    cv2.rectangle(vis,(x,y),(x+w,y+h),(0,0,255),3)
    cv2.putText(vis,str(i),(x+3,max(20,y+20)),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,140,0),2)
    for wd in l.words:
        wx,wy,ww,wh=wd.bbox
        cv2.rectangle(vis,(wx,wy),(wx+ww,wy+wh),(255,120,0),2)
cv2.imwrite("storage/tmp/dataset_overlay.jpg", vis)
print(len(lines), r.gray.shape)
