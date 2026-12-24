"""Construct manually labelled local samples. No test examples enter training."""
import sys
from pathlib import Path
import cv2
from advisor import screenshot_table
from samples import masked, save

directory=Path('build/jj-training')
def add(name,path,hand,left='',right='',split='train'):
    image=cv2.imread(str(path))
    assert image is not None,path
    game=screenshot_table(image) if image.shape[1]>1600 else image
    save(directory,name,masked(game),dict(labels=[hand,left,right],split=split,reviewed=True))

add('deal-a',sys.argv[1],'D2AAKKKQ998755544')
add('deal-b-1','build/table6.png','D2AQJJT999887655543','A','7')
add('deal-b-2','build/table27.png','DAQJJT999887655543','','X')
add('deal-b-3','build/table39.png','AQJJT999887655543')
add('deal-b-4','build/table60.png','AQJJT9998876543','22')
add('deal-c-1',sys.argv[2],'D22AKKQJTT9977655443',split='validation')
add('deal-c-2',sys.argv[3],'22AKQJTT97765443',split='validation')

