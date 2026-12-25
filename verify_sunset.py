"""Regression for 20261224_161626.mp4. Run with the local recording path."""
import sys
import cv2
from counter import read_bar
from advisor import Advisor, inspect_table, landlord

video=cv2.VideoCapture(sys.argv[1])
assert video.isOpened()
frames={
    28: ('22AKQJT9877766333','44455','play',32),
    28.6: ('22AKQJT9877766333','44455','play',32),
    35.75: ('22AKQJT98333','AAA66','forced',27),
    43: ('22AKQJT98333','99','play',25),
    48: ('AKQJT98333','','play',25),
}
session=Advisor()
checked=0
for index in range(1080):
    assert video.grab()
    t=index/20
    if t not in frames and (index%5 or 9<=t<15):
        continue
    ok,image=video.retrieve()
    assert ok
    # The player moves the game window between bidding and play.
    area=image[333:1186,581:1981] if t<9 else image[340:1193,455:1855]
    assert landlord(area)==(-1 if t<9 else 1),t
    checked+=1
    if t in frames:
        hand,left,state,total=frames[t]
        frame=inspect_table(area)
        assert frame==((hand,left,''),1,state),(t,frame)
        bar=read_bar(area)
        assert bar and sum(bar)==total,(t,bar)
        session.update(frame)
        message=session.update(frame)
        print(t,message)
        assert message=='要不起' if state=='forced' else message.startswith('出 ')
video.release()
print('Seat checks:',checked)
