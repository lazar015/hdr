import sys, numpy as np
from PIL import Image
from rembg import remove, new_session
src='/tmp/claude-0/-home-user-hdr/b74bec19-8adc-5fea-b952-3d29017151d4/images/2.jpg'
im=Image.open(src).convert('RGB')
model=sys.argv[1]
s=new_session(model)
# hand+box crop
c=im.crop((460,520,1360,1020))
m=remove(c,session=s,only_mask=True); m.save(f'hand_{model}.png')
# full image
m2=remove(im,session=s,only_mask=True); m2.save(f'full_{model}.png')
print(model,'done')
