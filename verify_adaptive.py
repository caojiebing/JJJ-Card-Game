"""Offline regression and warm scan timings using the verify_jj captures."""
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

import advisor
import jj_recognition as jj
from table_image import prepare_table


def scan(image,cache=None):
    with patch('advisor.capture',new=lambda:image):
        return advisor.scan_window(cache=cache)


def verify():
    cache=jj.RowCache()
    checked=0
    for number in (6,33,60):
        image=cv2.imread(f'build/table{number}.png')
        assert image is not None
        expected=scan(image)
        assert expected[1] is None and '?' not in ''.join(expected[0][0])
        for scale in (1,.6,1.25):
            resized=cv2.resize(image,None,fx=scale,fy=scale)
            for x,y,color in [(90,0,0),(0,60,45),(120,80,255)]:
                padded=cv2.copyMakeBorder(resized,y,y,x,x,cv2.BORDER_CONSTANT,
                                          value=(color,)*3)
                assert np.array_equal(prepare_table(padded),prepare_table(resized))
                result=scan(padded,cache)
                assert result[:2]==expected[:2],(number,scale,x,y,result)
                checked+=1
        for brightness in (.75,.65):
            result=scan(cv2.convertScaleAbs(image,alpha=brightness),cache)
            assert result[:2]==expected[:2],(number,brightness,result)
            checked+=1
    print('Padded / dimmed scans:',checked)

    image=cv2.imread('build/table6.png')
    table=prepare_table(image)
    for color in [(42,96,39),(10,70,185),(225,220,210),(160,100,69)]:
        variant=table.copy()
        variant[134:344,260:1150]=color
        for x in (326,977):
            variant[167:317,x-2:x+103]=table[167:317,x-2:x+103]
        assert scan(variant,cache)[0]==(('D2AQJJT999887655543','A','7'),0,'play')
    print('Synthetic table backgrounds: 4')
    with patch.object(jj,'combine',return_value='AQJJT999887655543') as combine:
        assert jj.recognize(table,('A','',''),-1,bidding=True)==('AQJJT999887655543','','')
        assert combine.call_count==1
    cache=jj.RowCache()
    with patch.object(jj,'combine',wraps=jj.combine) as combine:
        first=scan(image,cache)
        assert scan(image.copy(),cache)==first and combine.call_count==3
        changed=image.copy()
        changed[-789+180,300,0]^=1
        scan(changed,cache)
        assert combine.call_count==4
        with patch.object(jj,'active_model','cards.weights'):
            scan(changed,cache)
            assert combine.call_count==7
    for mode in (None,cache):
        scan(image,mode)
        times=[]
        for _ in range(12):
            start=perf_counter()
            assert scan(image,mode)==first
            times.append((perf_counter()-start)*1000)
        print('cached' if mode else 'uncached','median ms',round(np.median(times),2))


if __name__=='__main__':
    verify()
