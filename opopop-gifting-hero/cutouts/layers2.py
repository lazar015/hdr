import numpy as np, cv2, json
from PIL import Image
src='/tmp/claude-0/-home-user-hdr/b74bec19-8adc-5fea-b952-3d29017151d4/images/2.jpg'
im=np.array(Image.open(src).convert('RGB')).astype(np.float32); H,W=im.shape[:2]
crop=np.array(Image.open('arm_bfull.png').convert('L')).astype(np.float32)/255
full=np.array(Image.open('full_birefnet-general-lite.png').convert('L')).astype(np.float32)/255
hand=np.zeros((H,W),np.float32); hand[500:1060,440:1420]=crop
sl=np.zeros_like(hand); sl[:,880:1340]=full[:,880:1340]; hand=np.maximum(hand,sl)
zone=np.zeros_like(hand); zone[800:1000,900:1300]=1
closed=cv2.morphologyEx((hand>0.5).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(35,35))).astype(np.float32)
hand=np.where(zone>0,np.maximum(hand,closed),hand)
hand[:,1300:]=0; hand[:, :470]=0; hand[:520,:]=0; hand[1040:,:]=0
SEAM=1195
wall=np.array([10,14,13],np.float32)
d=np.abs(im-wall).max(axis=2); key=np.clip((d-13)/30,0,1)
sleeve=(cv2.GaussianBlur(hand,(0,0),2)>0.35).astype(np.float32)
# remove sleeve/hand from tree only left of the seam (feathered over 16px)
ramp=np.clip((np.arange(W)-SEAM)/16+1,0,1)[None,:]   # 0 left of SEAM-16, 1 at SEAM
x0=1030
tk=key.copy(); tk[:,:x0]=0
tk=tk*(1-sleeve*(1-ramp))
b=(tk>0.35).astype(np.uint8)*255
hull=cv2.morphologyEx(b,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(45,45)))
ff=hull.copy(); m=np.zeros((H+2,W+2),np.uint8); cv2.floodFill(ff,m,(5,5),255); hull=hull|cv2.bitwise_not(ff)
hull=cv2.erode(hull,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
hullf=cv2.GaussianBlur(hull.astype(np.float32)/255,(0,0),10)
zn=cv2.GaussianBlur(cv2.dilate(hull,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(91,91))).astype(np.float32)/255,(0,0),8)
alpha=np.maximum(tk*zn,hullf*(1-sleeve*(1-ramp)))
# make the stub region solid where sleeve continues into tree
alpha=np.maximum(alpha,sleeve*ramp)
alpha[:,:x0]=0
tree=np.dstack([im,alpha*255]).clip(0,255).astype(np.uint8)[:,x0:]
Image.fromarray(tree,'RGBA').save('L_tree.png')
ha=Image.fromarray(np.dstack([im,hand*255]).clip(0,255).astype(np.uint8),'RGBA'); bb=ha.getbbox(); ha.crop(bb).save('L_hand.png')
# tree light positions (saturated bright small blobs) in tree-layer %
hsv=cv2.cvtColor(im.astype(np.uint8),cv2.COLOR_RGB2HSV)
lm=((hsv[...,1]>150)&(hsv[...,2]>170)).astype(np.uint8); lm[:,:x0+60]=0
n,lab,st,cen=cv2.connectedComponentsWithStats(lm)
pts=[(int(c[0]-x0),int(c[1]),int(s[4]),tuple(int(v) for v in im[int(c[1]),int(c[0])])) for c,s in zip(cen[1:],st[1:]) if 25<s[4]<400]
json.dump({'hand_bbox':bb,'x0':x0,'tree_size':[W-x0,H],'lights':pts},open('geom.json','w'))
print(bb,len(pts))
