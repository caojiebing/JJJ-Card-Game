"""Regression for a left-side shop panel and a partially clipped desktop screenshot."""
import sys
from unittest.mock import patch

import cv2
import numpy as np
import advisor
from table_image import prepare_table


def scan(image):
    with patch('advisor.capture',return_value=image):
        return advisor.scan_window()[0]


def verify():
    for number in (0,6,33,60):
        original=cv2.imread(f'build/table{number}.png')
        expected=scan(original)
        for width,side in ((1400,328),(1523,621),(1523,328)):
            height=round(width*9/16)
            table=cv2.resize(original[-789:],(width,height))
            client=np.full((height+65,side+width,3),255,np.uint8)
            client[65:,side:]=table
            client[120:195,:side-24]=192
            client[300:560,side-9:side]=178
            client[235:295,50:side-40]=(40,160,240)
            assert prepare_table(client).shape==(789,1400,3)
            assert scan(client)==expected,(number,width,side)
    with patch('advisor.capture',return_value=np.zeros((922,2144,3),np.uint8)):
        try:
            advisor.scan_window()
        except ValueError as error:
            assert '未定位牌桌' in str(error)
        else:
            raise AssertionError('An invalid table must not look like an empty hand')


def verify_capture(path):
    desktop=cv2.imread(path)
    clipped=desktop[301:1221,:1851]
    full=cv2.copyMakeBorder(clipped,0,2,293,0,cv2.BORDER_CONSTANT)
    for client in (clipped,full,advisor.screenshot_table(desktop)):
        frame=scan(client)
        assert frame==(('', '', ''),0,'settled'),frame
        assert advisor.Advisor().update(frame)=='本局结束'


if __name__=='__main__':
    verify()
    if len(sys.argv)>1:
        verify_capture(sys.argv[1])
    print('Sidebar OK')
