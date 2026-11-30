import numpy as np, cv2
from PIL import Image
src='/tmp/claude-0/-home-user-hdr/b74bec19-8adc-5fea-b952-3d29017151d4/images/2.jpg'
im=np.array(Image.open(src).convert('RGB')).astype(np.float32)
H,W=im.shape[:2]
# ---------- hand/box/sleeve mask ----------
crop=np.array(Image.open('arm_bfull.png').convert('L')).astype(np.float32)/255  # region (440,500)-(1420,1060)
full=np.array(Image.open('full_birefnet-general-lite.png').convert('L')).astype(np.float32)/255
hand=np.zeros((H,W),np.float32)
hand[500:1060,440:1420]=crop
sl=np.zeros_like(hand); sl[:,880:1340]=full[:,880:1340]
hand=np.maximum(hand,sl)
zone=np.zeros_like(hand); zone[800:1000,900:1300]=1
closed=cv2.morphologyEx((hand>0.5).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(35,35))).astype(np.float32)
hand=np.where(zone>0,np.maximum(hand,closed),hand)
hand[:,1300:]=0
hand[:, :470]=0; hand[:520,:]=0; hand[1040:,:]=0
np.save('hand_a.npy',hand)
# ---------- tree key ----------
wall=np.array([10,14,13],np.float32)
d=np.abs(im-wall).max(axis=2)
# local wall estimate: wall brightness varies slightly; use 12 as noise floor
key=np.clip((d-13)/30,0,1)
sleeve_strong=(cv2.GaussianBlur(hand,(0,0),2)>0.35).astype(np.uint8)
x0=1030
treekey=key.copy(); treekey[:,:x0]=0
treekey[sleeve_strong>0]=0
# hull: solid silhouette
b=(treekey>0.35).astype(np.uint8)*255
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(45,45))
hull=cv2.morphologyEx(b,cv2.MORPH_CLOSE,k)
# fill holes
ff=hull.copy(); mask=np.zeros((H+2,W+2),np.uint8); cv2.floodFill(ff,mask,(5,5),255); hull=hull|cv2.bitwise_not(ff)
hull=cv2.erode(hull,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
hullf=cv2.GaussianBlur(hull.astype(np.float32)/255,(0,0),10)
zone=cv2.dilate(hull,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(91,91)))
zone=cv2.GaussianBlur(zone.astype(np.float32)/255,(0,0),8)
alpha=np.maximum(treekey*zone,hullf)
# ---------- rebuild tree behind arm ----------
R=np.zeros((H,W),np.uint8); R[785:1015,1200:1365]=1
R=R*cv2.dilate(sleeve_strong,np.ones((41,41),np.uint8))
R[:, 1290:1365]=np.maximum(R[:,1290:1365], (np.arange(H)[:,None]>=790)&(np.arange(H)[:,None]<=1010))
edge=cv2.GaussianBlur(R.astype(np.float32),(0,0),9)
DX,DY=260,30
patch=np.roll(np.roll(im,-DY,axis=0),-DX,axis=1)
pd=np.abs(patch-wall).max(axis=2); pkey=np.clip((pd-13)/30,0,1)
af=np.clip(edge*2.2-1.1+pkey*edge*1.6,0,1)
rgb=im*(1-af[...,None])+patch*af[...,None]
alpha=np.maximum(alpha*(1-(edge>0.02)*(sleeve_strong>0)),af)
alpha[:,:x0]=0
# soft left boundary on tree crop
out=np.dstack([rgb,alpha*255]).clip(0,255).astype(np.uint8)
tree=Image.fromarray(out[:,x0:],'RGBA')
tree.save('tree_layer.png')
# hand layer rgba, trimmed
ha=np.dstack([im,hand*255]).clip(0,255).astype(np.uint8)
hi=Image.fromarray(ha,'RGBA'); bb=hi.getbbox(); print('hand bbox',bb); hi.crop(bb).save('hand_layer.png')
Image.fromarray((alpha*255).astype(np.uint8)[:,x0:]).save('tree_alpha.png')
print('tree x0',x0, tree.size)
