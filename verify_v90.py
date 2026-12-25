"""Rank-only replays for single-card tie breaks and live search."""
import advisor
import engine as e
import random
from time import perf_counter
from threading import Event
from unittest.mock import patch
from verify_v80 import replay


def verify():
    history=[tuple(map(e.cards,t)) for t in [
        ('','','34567'),('','89TJQ',''),('','4555','')]]
    assert e.suggest(e.cards('22KKQJJTTT98763'),[9],[],0,history,
                     (2,2,4,2,2,1,0,1,2,2,2,0,2,2),(7,17),plan=[])=='J'
    plan=replay('AJT98876655443333','QJT98','',1,
                [('','44',''),('55','99',''),('TT','AA','')],
                (2,4,1,4,3,2,0,0,1,3,2,0,0,0),(9,13),'')
    trace={'clock_seconds':15}
    with patch.object(e,'rollout',side_effect=lambda i,s,m,*args: 1. if m else -1.):
        assert e.deepen(plan,4,Event(),trace)[0]=='3 3 3 3'
    assert trace['early_decision'] and trace['trials']==48
    assert trace['finish_sample'] and trace['depth']==117
    with e.start_workers() as pool:
        with patch.object(e,'LEVELS',(*e.LEVELS[:4],('test',30.,7,16,96))):
            trace={}
            assert e.deepen(plan,4,Event(),trace,pool=pool)[0]=='不出',trace
            assert trace['trials']>=96
            print(trace['means'])
        later=replay('AJT98876655443333','D','',1,
                     [('','44',''),('55','99',''),('TT','AA',''),('','89TJQ',''),('','6KKK','')],
                     (1,4,1,1,3,2,0,0,1,3,1,0,0,0),(4,13),'')
        info,seat,pools,sizes,base,_=later
        assert info.legal_actions[base]==[3]*4
        choices=[info.legal_actions.index([]),base]
        for seed in (513,914):
            with patch.object(e,'Random',lambda _:random.Random(seed)):
                rows=list(e.sampled_deals(pools,sizes,seat,(),128,e.pass_evidence(info,seat)))
            trials=e._ordered_trials(rows,info,seat,choices,162,perf_counter()+30,
                                     Event(),False,pool,[128])
            outcomes=[v for _,v,_ in trials]
            assert len(outcomes)==128
            wins=[sum(v[j]==1 for v in outcomes) for j in range(2)]
            print(seed,wins)
            assert wins[0]>wins[1]


if __name__=='__main__':
    verify()
    print('V9.0 OK')
