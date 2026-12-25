"""Compare fixed late-game positions with the packaged V8.3 policy."""
from collections import Counter
from random import Random
from threading import Event
from time import perf_counter
from unittest.mock import patch
import sys

import engine
from engine import DECK, cards, deepen, show, suggest
from verify_endgame import counts


def verify():
    plans=[]
    suggest(cards('99TQA'),[],[],2,bar=counts(cards('598822K5T')),
            remaining=(3,6),plan=plans)
    plan=plans[0]
    trace={}
    assert deepen(plan,2,Event(),trace)==('10','残局已算完')
    wins=dict(trace['wins'])
    assert (wins['9'],wins['10'],trace['total'])==(43,67,84)
    # Independent policy replay, with each player seeing only their own hand.
    info,seat,pools,sizes,*_=plan
    rows=engine.short_deals(pools,sizes,seat,())
    with patch.object(engine,'_worker_cache',{}):
        for rank,expected in [(9,61),(10,76)]:
            won=sum(w for r,l,w in rows if engine.rollout(
                info,seat,[rank],r,l,42,perf_counter()+5,Event())==1)
            assert won==expected,won
    # An unfinished tree must never supply a partial ranking.
    trace={}
    with patch('engine.evaluate',return_value=None) as solver, patch(
            'engine.rollout',return_value=0.):
        deepen(plan,2,Event(),trace,seconds=2)
        assert 0<solver.call_args.args[7]<=.5
        assert trace['trials'] and 'wins' not in trace
    stop=Event()
    with patch('engine.evaluate',side_effect=lambda *args: stop.set()), patch(
            'engine.rollout') as rollout:
        assert deepen(plan,2,stop)[1]=='沿用快答'
        rollout.assert_not_called()


def compare():
    from PyInstaller.archive.readers import CArchiveReader
    archive=CArchiveReader('dist/JJAdvisor-v8.3.exe').open_embedded_archive('PYZ.pyz')
    prior={'__file__':engine.__file__}
    exec(archive.extract('engine'),prior)
    rng=Random(840)
    stats=Counter()
    for i in range(36):
        size=9+i%2
        n=rng.randint(3,15-size)
        right=rng.randint(2,size-2)
        deal=rng.sample(list(DECK.elements()),n+size)
        hand=sorted(deal[:n])
        bar=counts(deal[n:])
        plans=[]
        suggest(hand,[],[],i%3,bar=bar,remaining=(size-right,right),plan=plans)
        if not plans:
            stats['immediate']+=1
            continue
        trace={}
        start=perf_counter()
        new=deepen(plans[0],2,Event(),trace)[0]
        elapsed=perf_counter()-start
        if trace['reason']!='endgame':
            stats[trace['reason']]+=1
            continue
        old=prior['deepen'](plans[0],2,Event())[0]
        wins=dict(trace['wins'])
        a,b=wins[old],wins[new]
        stats['tested']+=1
        stats['higher']+=b>a
        stats['lower']+=a>b
        stats['before']+=a/trace['total']
        stats['after']+=b/trace['total']
        print(i,show(hand),show(deal[n:]),right,old,new,a,b,trace['total'],round(elapsed,3),flush=True)
    print(stats)


if __name__=='__main__':
    verify()
    print('V8.4 OK')
    if '--compare' in sys.argv:
        compare()
