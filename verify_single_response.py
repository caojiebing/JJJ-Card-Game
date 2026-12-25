"""Replay the landlord's response to 8 and guard the pass tie-break."""
from threading import Event
from unittest.mock import patch

import numpy as np

from engine import cards, deepen, suggest


def verify():
    history=[tuple(map(cards,row)) for row in [
        ('','','778899'),('','','3QQQ'),('4KKK','',''),('9','T','2'),
        ('','X',''),('','334455',''),('','6667','')]]
    bar=(0,3,2,1,1,0,2,1,1,1,1,1,1,1)
    plan=[]
    trace={}
    move=suggest(cards('5TJJJJAAD'),[8],[],0,history,bar,(4,12),
                 plan=plan,trace=trace,bottom=cards('77T'))
    assert move=='10', (move,trace['scores'])
    assert trace['policy_override']['from_move']=='不出'
    stop=Event()
    stop.set()
    assert deepen(plan[0],4,stop)[0]=='10'
    assert deepen(plan[0],4,Event(),seconds=2)[0]=='10'

    def response(hand='5TD',seat=0,sizes=(4,12),gap=.01,counts=bar):
        def score(role,obs):
            return np.array([.9 if not m else .9-gap if m==[10] else .6
                             for m in obs['legal_actions']])
        with patch('engine.scores',side_effect=score):
            return suggest(cards(hand),[8],[],seat,[],counts,sizes,plan=[])
    assert response()=='10'
    assert response('5TTD')=='不出'
    assert response('6789TD')=='不出'
    assert response('5T')=='不出'
    assert response(seat=2)=='不出'
    assert response(sizes=(8,8))=='不出'
    assert response(counts=None)=='不出'
    assert response(gap=.05)=='不出'


if __name__=='__main__':
    verify()
    print('Single response OK')
