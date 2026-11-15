import fitz, cv2, numpy as np
from pathlib import Path
pdfs=sorted(Path('dataset').glob('*.pdf'))
thumbs=[]
for p in pdfs:
    doc=fitz.open(p)
    page=doc[0]
    pix=page.get_pixmap(dpi=60, colorspace=fitz.csRGB, alpha=False)
    img=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
    img=cv2.cvtColor(img,cv2.COLOR_RGB2BGR)
    h,w=img.shape[:2]
    scale=min(360/w, 480/h)
    img=cv2.resize(img,(int(w*scale),int(h*scale)))
    canvas=np.full((520,380,3),255,np.uint8)
    canvas[30:30+img.shape[0],10:10+img.shape[1]]=img
    cv2.putText(canvas,str(len(thumbs)),(6,20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),1)
    thumbs.append(canvas)
    doc.close()
rows=[]
for i in range(0,len(thumbs),4):
    row=thumbs[i:i+4]
    while len(row)<4: row.append(np.full((520,380,3),255,np.uint8))
    rows.append(np.hstack(row))
sheet=np.vstack(rows)
cv2.imwrite('storage/tmp/dataset_contact.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY,85])
for i,p in enumerate(pdfs): print(i,p.name)
print(sheet.shape)
