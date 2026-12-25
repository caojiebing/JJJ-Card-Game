"""Replay critical turns without requiring the local log or capturing a window."""
from pathlib import Path
from threading import Event
from unittest.mock import patch

from engine import cards, closing_move, deepen, suggest
from decision_log import DecisionLog


def replay(hand,left,right,seat,rounds,bar,sizes,bottom):
    plan=[]
    history=[tuple(map(cards,row)) for row in rounds]
    suggest(cards(hand),cards(left),cards(right),seat,history,bar,sizes,
            plan=plan,bottom=cards(bottom))
    return plan[0]


def verify():
    assert closing_move(cards('D33'),[cards('D')],[cards('AA22')])==[30]
    assert not closing_move(cards('D33'),[cards('D')],[cards('6666')])
    assert not closing_move(cards('X33'),[cards('X')],[cards('A2'),cards('D2')])
    # Leading the low straight can lose control. The big joker cannot be
    # beaten here and leaves the whole straight for the next turn.
    plan=replay('34567D','','',0,[],(0,)+(1,)*13,(6,7),'')
    trace={}
    assert deepen(plan,4,Event(),trace)[0]=='大王'
    assert trace['reason']=='forced_finish'
    plan=replay('5667892D','','',0,[('','','33444'),('','','7'),('8','2',''),
                ('','89TJQK','9TJQKA')],(1,2,3,2,2,2,2,1,1,2,2,3,1,2),(10,16),'356')
    trace={}
    with patch('engine.rollout',side_effect=lambda info,seat,m,*args: 1. if m==[6] else 0.):
        assert deepen(plan,4,Event(),trace)[0]=='6'
        assert '6' in trace['candidates'] and 'focus' not in trace and trace['finish_sample']
        assert trace['reason']=='improved'
        assert trace['extended'] and trace['trials']==1152
    plan=replay('7QKK','TT','88',1,[('','345678','56789T'),('','','34567'),('','','44')],
                (2,4,4,2,3,4,1,3,0,0,1,1,0,2),(12,15),'5TJ')
    trace={}
    with patch('engine.rollout',return_value=0.):
        assert deepen(plan,4,Event(),trace)[0]=='不出'
        assert 0<trace['risks']['big_joker']<1 and 'bomb' in trace['risks']
    log=DecisionLog(Path('.'))
    log.pending=dict(context={},seat=1,reason='model',table=('', '77','K'),before_table=(2,None))
    assert log.estimate_result()['result']=='loss'
    log.pending['seat']=2
    assert log.estimate_result()['result']=='win'
    log.pending['before_table']=None
    assert log.estimate_result() is None


if __name__=='__main__':
    verify()
    print('V8.0 OK')
