from pathlib import Path
import cv2
import numpy as np

# Only normalized digit and header masks are bundled, never the table screenshots.
def mask(i,x,y,w,h):
    a=cv2.imread(str(Path('build')/f'table{i}.png'))[y:y+h,x:x+w,2]
    return cv2.normalize(a,None,0,255,cv2.NORM_MINMAX)

digits=[mask(i,x-9,114,18,21) for i,x in [(33,499),(6,499),(6,582),(6,541),(6,623)]]
np.savez('data/digits.npz',digits=digits,header=mask(6,485,85,558,22))
