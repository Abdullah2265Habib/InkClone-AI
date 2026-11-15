from PIL import Image
im = Image.open('inspect_page_1.png')
print(im.size)
# crop the "Assignment 3" heading region based on visual inspection
w,h = im.size
crop = im.crop((int(0.13*w), int(0.08*h), int(0.55*w), int(0.15*h)))
crop.save('inspect_line.png')
print(crop.size)
