import fitz
p = 'dataset/23F-3061 PDC assignment 3.pdf'
d = fitz.open(p)
for i,pg in enumerate(d):
    pix = pg.get_pixmap(dpi=110)
    pix.save(f'inspect_page_{i+1}.png')
print('ok', d.page_count)
