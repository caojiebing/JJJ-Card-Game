"""Replay actual hand changes with no game counter or seat OCR."""
from unittest.mock import patch
import cv2
from advisor import Advisor, scan_window
from engine import cards


def see(hand,left='',right='',state='play',sizes=None):
    frame=((hand,left,right),1,state)
    for _ in range(3):
        session.update(frame,remaining=sizes,instant=True)


session=Advisor()
hand='D2AAKQJJT87766533'
see(hand,'876543',state='forced')
see(hand,'876543','KQJT98','wait')
see(hand,'','KQJT98','forced')
see(hand,'','T','wait')
see(hand,'K','T')
assert session.counter.sizes==(13,10)
see(hand.replace('2',''),state='wait')
see(hand.replace('2',''))
assert session.counter.counts==(1,3,2,1,2,1,1,3,1,1,1,2,3,1)
assert session.counter.played[0]==(17,)
assert session.plan and len(session.plan[0][0].other_hand_cards)==23
assert session.plan[0][0].played_cards['landlord']==cards('345678K')
assert session.plan[0][0].played_cards['landlord_up']==cards('89TJQK')+cards('T')

# Follow what was actually played, even when it differs from the recommendation.
# Lead a 3 so that the next player's 5 can legally beat it.
next_hand=hand.replace('2','').replace('3','',1)
see(next_hand,'','5','wait')
assert session.counter.played[0]==(17,3)
see(next_hand,'','5')
assert session.counter.sizes==(13,9)
assert session.history[-1][2]==[3]
# A second 5 is legal after two passes. The same applies to the two aces.
see(next_hand,'','','wait',(13,9))
see(next_hand,'','5','play',(13,8))
assert session.counter.sizes==(13,8) and session.history[-1][2]==[]
see(next_hand,'','','wait',(13,8))
see(next_hand,'A','6','play',(12,7))
see(next_hand,'','','wait',(12,7))
see(next_hand,'A','','play',(11,7))
assert session.counter.sizes==(11,7) and session.history[-1][2]==[]
assert session.counter.played[1].count(14)==2
assert session.counter.played[2].count(5)==2
session.update((('','',''),-1,'wait'))
assert not session.history and session.counter.counts is None
see(next_hand,'A','5',sizes=(11,8))
assert session.counter.estimated and not session.plan
session.reset()
see(hand,'K','T',sizes=(13,10))
assert session.counter.estimated and not session.plan
# Ensure live recognition works with the entire top strip blank.
image=cv2.imread('build/table6.png')
image[-789:-700,455:1070]=0
with patch('advisor.capture',return_value=image),patch('counter.read_bar',side_effect=AssertionError):
    frame,bar,*_=scan_window()
    assert bar is None and frame[0]==('D2AQJJT999887655543','A','7')
print('Local counter OK')
