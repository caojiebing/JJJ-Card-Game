"""Cross-check secure search, duplicate samples and optional local loss cases."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
import sys
from threading import Event
from time import perf_counter
from unittest.mock import patch

import engine as e
import resnet_policy
from secure_finish import prove, take_control
from verify_endgame import counts
from verify_v102 import reference


def check():
    plans=[]
    e.suggest([12,13,14],[],[],0,bar=counts([3,4,5,6]),remaining=(2,2),plan=plans)
    plan=plans[0]
    trace={}
    e.deepen(plan,2,Event(),trace,profile='secure')
    assert trace['reason']=='forced_finish' and trace['proof_worlds']==6
    stop=Event()
    stop.set()
    assert prove(plan,perf_counter()+1,stop) is None
    assert prove(plan,0,Event()) is None
    assert prove((*plan[:2],(),*plan[3:]),perf_counter()+1,Event()) is None

    rng=Random(106)
    checked=proved=0
    for i in range(90):
        deck=rng.sample(list(e.DECK.elements()),10)
        hand,pool=sorted(deck[:4]),sorted(deck[4:])
        plans=[]
        e.suggest(hand,[],[],i%3,bar=counts(pool),remaining=(4,2),plan=plans)
        if not plans or len(plans[0][2])!=1:
            continue
        checked+=1
        result=prove(plans[0],perf_counter()+1,Event())
        if result:
            wins=reference(hand,plans[0][0].legal_actions,i%3,pool,2)
            assert wins[result[0]]==15,(hand,pool,i%3,wins)
            proved+=1
    assert checked>=40 and 0<proved<checked

    with patch.object(e,'scores',return_value=e.np.array([0.,1.])):
        for seat in (0,2,1):
            plans=[]
            move=e.suggest([3,4,9],[],[6],seat,bar=counts([5,7,8,10]),
                           remaining=(3,1),plan=plans,secure=True)
            if seat==1:
                assert move=='不出'
                continue
            assert move=='9' and [] in plans[0][0].legal_actions
            assert take_control(plans[0])[0].legal_actions==[[9]]
            assert e.deepen(plans[0],2,Event(),profile='secure')[0]=='9'
            assert [] in plans[0][0].legal_actions

    info=plan[0]
    with ThreadPoolExecutor(2) as workers:
        for executor in (None,workers):
            report={}
            rows=[((3,4),(5,6),i+1) for i in range(8)]
            with patch.object(e,'rollout',return_value=.125) as run:
                results=list(e._ordered_trials(rows,info,0,[0,1],8,perf_counter()+5,
                             Event(),False,executor,[8],trace=report,optimized=True))
                assert run.call_count==2 and report['reused_trials']==7
                assert [r for r,_,_ in results]==rows
                assert all(list(v)==[.125,.125] for _,v,_ in results)
    with patch.object(resnet_policy,'_replies',{}),patch.object(resnet_policy,'propose',return_value=1) as net:
        for _ in range(2):
            assert resnet_policy.cached_reply(info)==1
        info.legal_actions.reverse()
        resnet_policy.cached_reply(info)
        assert net.call_count==2
    print('V10.6 OK',checked,'trees,',proved,'verified wins')


def replay(path):
    rows=Path(path).read_text(encoding='utf8').splitlines()
    assert rows and len(rows)==len(set(rows))
    for line in rows:
        row=json.loads(line)
        plan=e.replay_plan(row)
        legal=[e.show(move) or '不出' for move in plan[0].legal_actions]
        answer,_=e.deepen(plan,2,Event(),seconds=.25,profile='secure',sample_cap=24)
        assert row['actual'] in legal and answer in legal
    print('Legal replays',len(rows))


if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        replay(sys.argv[1])
