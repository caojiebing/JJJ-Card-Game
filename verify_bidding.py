"""Run against the JJ recording ending in 174501.mp4."""
import sys
import cv2
from advisor import Advisor, inspect_table, turn_state
from engine import cards, bid_score

video=cv2.VideoCapture(sys.argv[1])
assert video.isOpened()
for t,minimum,expected in [(82,1,'建议叫 2 分'),(293,3,'建议不叫'),(336,1,'建议叫 1 分')]:
    video.set(1,t*20)
    ok,screen=video.read()
    assert ok
    table=screen[337:1192,455:1855]
    for scale in (1,.8,2/3):
        a=cv2.resize(table,None,fx=scale,fy=scale)
        frame=inspect_table(a)
        assert frame[2]=='bid'+str(minimum),(t,scale,frame)
        app=Advisor()
        app.update(frame)
        assert app.update(frame)==expected,(t,frame,app.message)
        assert app.update((('','',''),-1,'wait'))=='等待发牌'
    if t==82:
        # Simulate a prior 1-point bid by dimming the 1-point button.
        table[-370:-281,456:686]=105
        assert turn_state(table)=='bid2'
video.release()
for minimum in (1,2,3):
    assert bid_score(cards('DX22AAKKQQJJ99887'),minimum)==3
    assert bid_score(cards('33445566778899TJK'),minimum)==0
assert bid_score(cards('X2AKQJTT887665433'),2)==0
assert Advisor().update((('3344','',''),-1,'bid1'))=='等待手牌完整'
print('Bidding OK')
