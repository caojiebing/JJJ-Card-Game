import sys, cv2
import numpy as np
from PIL import Image, ImageFont, ImageDraw

# Store normalized binary glyphs only, never the screenshot or player details.
samples = {}
def add(rank, a):
    x,y,w,h=cv2.boundingRect(a)
    samples[rank+str(len(samples))]=cv2.resize(a[y:y+h,x:x+w],(32,48),interpolation=cv2.INTER_AREA)

img=cv2.imread(sys.argv[1])
for j,r in enumerate('D2AAKKKQ998755544'):
    x=round(45+75.5*j)
    a=(img[626:694,x-26:x+26,1]<125).astype('uint8')*255
    if r=='D':
        add('W',a[:39])
    else:
        add(r,a)
        if r=='9':
            add('6',a[::-1,::-1])
for font in ('timesbd','times','arialbd','georgiab'):
    for rank in '36JT':
        im=Image.new('L',(180,130))
        ImageDraw.Draw(im).text((0,0),'10' if rank=='T' else rank,255,font=ImageFont.truetype(font+'.ttf',100))
        add(rank,np.array(im))
np.savez('data/glyphs.npz',**samples)

