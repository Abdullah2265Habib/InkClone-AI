import os, time
os.environ['HF_HOME'] = os.path.abspath('storage/models')
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
print('loading model...', flush=True)
t0=time.time()
name='microsoft/trocr-base-handwritten'
processor = TrOCRProcessor.from_pretrained(name)
model = VisionEncoderDecoderModel.from_pretrained(name)
model.eval()
print('loaded in', round(time.time()-t0,1), 's', flush=True)
img = Image.open('inspect_line.png').convert('RGB')
pv = processor(images=img, return_tensors='pt').pixel_values
t0=time.time()
with torch.inference_mode():
    out = model.generate(pv, max_new_tokens=64, output_scores=True, return_dict_in_generate=True)
text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
print('text:', repr(text), 'time', round(time.time()-t0,2), flush=True)
print('scores', len(out.scores), flush=True)
