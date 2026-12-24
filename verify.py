import sys
from unittest.mock import patch
import tkinter as tk
import cv2
from vision import read, capture, user
from engine import suggest, cards
from PIL import Image,ImageTk

user.SetProcessDPIAware()
image = cv2.imread(sys.argv[1])
hand = 'D2AAKKKQ998755544'
for scale in (.6,.8,1,1.25):
    assert read(cv2.resize(image,None,fx=scale,fy=scale))==(hand,'','')
assert read(cv2.imread(sys.argv[2]))==('','','')
for i in range(3):
    assert suggest(cards('33'),cards('44'),[],i)=='要不起'
    assert suggest(cards('45678'),cards('34567'),[],i)=='4 5 6 7 8'
    assert suggest(cards(hand),cards('33'),[],i) in ['4 4','9 9','5 5','K K','A A','不出']
print('models OK')
# Simulate table ranks by downscaling real glyphs into an empty area.
for x in (290,900):
    image[234:306,x:x+80]=cv2.resize(image[618:740,1147:1285],(80,72))
print('table',read(image))
root=tk.Tk()
root.title('JJ 识别测试')
photo=ImageTk.PhotoImage(Image.fromarray(image[:,:,::-1]))
tk.Label(root,image=photo,borderwidth=0).pack()
root.update()
find=user.FindWindowW
with patch.object(user,'FindWindowW',lambda cls,name:find(cls,'JJ 识别测试')):
    frame=capture()
    print('window',frame.shape,read(frame))
    assert read(frame)==(hand,'44','44')
root.destroy()

