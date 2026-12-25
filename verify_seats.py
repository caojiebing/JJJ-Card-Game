"""Regression on 20261224_174501.mp4. Supply the local recording path."""
import sys
import cv2
from counter import read_bar
from advisor import inspect_table, read_seats, cards, suggest

video=cv2.VideoCapture(sys.argv[1])
assert video.isOpened()
checks={14:(13,14),32:(13,14),65:(7,10),101:(16,16),125:(14,15),
        133:(13,15),139:(13,15),157:(13,9),172:(6,7),212:(19,17),
        226:(13,17),234:(13,17),243:(12,16),248:(12,16),260:(11,15),
        267:(7,14),271:(5,14),304:(13,17),322:(1,17),346:(17,17),
        355:(16,16),365:(15,16)}
for t,expected in checks.items():
    video.set(1,t*20)
    ok,screen=video.read()
    assert ok
    table=screen[337:1192,455:1855]
    values,seat,state=inspect_table(table)
    bar=read_bar(table)
    pair=read_seats(table,seat)
    assert pair==expected,(t,pair)
    assert read_seats(table,seat,bar[:5]) is None
    assert read_seats(table,seat,(0,)*14) is None
    if t in (248,322):
        # Archived counts isolate the policy on these two mid-game frames.
        trace={}
        move=suggest(*map(cards,values),seat,bar=bar,remaining=pair,trace=trace)
        assert trace['reason']=='model' and move==trace['scores'][0][0],(t,move)
        assert move==('4 4 4 5' if t==248 else '不出'),(t,move)
video.release()
print('Seat counts OK',len(checks))
