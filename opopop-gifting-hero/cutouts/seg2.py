from PIL import Image
from rembg import remove, new_session
im=Image.open('/tmp/claude-0/-home-user-hdr/b74bec19-8adc-5fea-b952-3d29017151d4/images/2.jpg').convert('RGB')
s=new_session('birefnet-general-lite')
remove(im.crop((440,500,1420,1060)),session=s,only_mask=True).save('arm_bfull.png')
remove(im.crop((900,0,2000,1657)),session=s,only_mask=True).save('tree_bfull.png')
print('ok')
