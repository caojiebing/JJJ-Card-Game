"""Five-deal regressions using ranks only. No desktop capture or private logs."""
from threading import Event
from unittest.mock import patch

import advisor
import engine
from engine import cards, deepen, suggest
from verify_v77 import observe, rounds


def first_deal():
    game=advisor.Advisor()
    game.seat=2
    game.history=rounds([('3337','','4449'),('','','789TJQKA'),('','','Q')])
    observe(game,'2J55','A','K')
    assert game.message=='建议过牌',game.message
    for left,right in [('A',''),('A','X'),('','X'),('D','X'),('D',''),('','')]:
        observe(game,'2J55',left,right,'wait')
    observe(game,'2J55','876543','','forced')
    assert game.history[-2:]==rounds([('K','A',''),('X','D','')]),game.history
    observe(game,'2J55',state='wait')
    observe(game,'2J55','','JT9876','forced')
    observe(game,'2J55',state='wait')
    observe(game,'2J55','','8','play',(None,7))
    assert game.counter.sizes==(9,7) and game.plan and not game.issue,game.issue
    observe(game,'J55',state='wait',sizes=(None,7))
    observe(game,'J55',sizes=(None,7))
    assert game.plan and game.counter.sizes==(9,7)
    # A non-forced response cannot be inferred from a fading table alone.
    trail=advisor.ActionTrail()
    for l,r in [('8','7'),('8',''),('','')]:
        trail.observe((('A5',l,r),2,'wait'),None,True)
    assert len(trail.build((cards('A5'),[],[]),(cards('A5'),[],[]),None))==1


def fourth_deal():
    game=advisor.Advisor()
    game.seat=1
    game.history=rounds([('','44','55'),('QQ','',''),('8','9','J'),('K','D','')])
    observe(game,'22AAKKQTT87763','JT9876','','forced',(7,None))
    assert game.counter.estimated and not game.plan and '张数不符' in game.issue


def candidates():
    plans=[]
    suggest(cards('447788TTJQKA'),[],[],1,
            rounds([('','3','6'),('T','K',''),('A','X','D'),('','','3'),
                    ('4','2',''),('','99',''),('KK','AA','22')]),
            (0,1,0,0,3,3,1,2,2,2,3,4,1,2),(12,12),plan=plans,bottom=cards('35A'))
    trace={}
    with patch('engine.rollout',return_value=0.):
        deepen(plans[0],4,Event(),trace)
    assert {'7','7 7','10 J Q K A'}<=set(trace['candidates'])
    plans=[]
    suggest(cards('55JQ2'),[],[],2,rounds([('3337','','4449'),('','','789TJQKA')]),
            (2,3,3,3,2,2,3,2,3,2,4,2,1,1),(17,16),plan=plans)
    trace={}
    with patch('engine.rollout',side_effect=lambda i,s,m,*a: 1. if m==[5,5] else -1.):
        assert deepen(plans[0],3,Event(),trace)[0]=='5 5'
    assert trace['finish_sample'] and 'focus' not in trace and trace['depth']==114
    assert len(trace['means'])==len(plans[0][0].legal_actions)
    return plans[0]


if __name__=='__main__':
    first_deal()
    fourth_deal()
    plan=candidates()
    with engine.start_workers() as pool:
        trace={}
        with patch.object(engine,'LEVELS',(*engine.LEVELS[:3],('test',45,5,12,128))):
            move,_=deepen(plan,3,Event(),trace,pool=pool)
        print(move,trace['trials'],trace['means'])
        assert trace['trials']==256 and move=='5 5'
    print('V8.7 OK')
