"""Deterministic strategy and optional comparison with the packaged V6.8."""
from collections import Counter
from unittest.mock import patch
import sys
import engine as e
from engine import cards, DECK, BAR_RANKS, late_pools, safe_finish, suggest
from endgame import evaluate, deals, legal

def counts(pool):
    return (sum(a in (20,30) for a in pool),)+tuple(pool.count(rank) for rank in BAR_RANKS)

def check():
    assert list(deals((3,3,4),1))==[((3,),(3,4),2),((4,),(3,3),1)]
    assert late_pools(DECK,counts(cards('X5')),(1,1))==((5,20),(5,30))
    assert not late_pools(DECK,counts(cards('X5')),(1,2))
    assert not late_pools(DECK,counts(cards('X5'))[:5],(1,1))
    assert not late_pools(DECK-Counter(cards('444')),counts(cards('44')),(1,1))
    assert not late_pools(DECK,counts(cards('3456789TJ')),(4,5))
    # Two passes give the previous leader the lead. A farmer may let a teammate win.
    for seat,expected in [(0,[0,0]),(1,[1,2]),(2,[1,0])]:
        assert evaluate(cards('37'),[[7],[]],seat,[4],[],[(6,8)],1)==(expected,2)
    assert evaluate(cards('37'),[[7],[]],1,[4],[],[(6,8)],1,seconds=0) is None
    assert safe_finish(cards('334455TJQKA'),[cards('TJQKA')],Counter(cards('888699')),None)
    assert not safe_finish(cards('334455TJQKA'),[cards('TJQKA')],Counter(cards('8888')),None)
    # Equal search results keep the policy choice. An incomplete search does too.
    args=(cards('47TQK2'),[],[],0)
    kwargs=dict(bar=counts(cards('345779A')),remaining=(3,4))
    with patch('engine.evaluate',return_value=None):
        original=suggest(*args,**kwargs)
    moves=list(map(list,e.ordered_actions(tuple(args[0]),())))
    wins,total=evaluate(args[0],moves,0,[],[],[tuple(cards('345779A'))],4,seconds=10)
    assert total==35 and wins[moves.index([17])]==25
    assert wins[moves.index(cards(original))]==total
    assert suggest(*args,**kwargs)==original
    # A strictly inferior policy action must be corrected by a complete search.
    with patch('engine.fpdou_policy.scores',return_value=e.np.array([0.,0.,0.,0.,.5,1.])), \
         patch('engine.evaluate',return_value=(wins,total)):
        assert suggest(*args,**kwargs)=='K'
    print('Endgame OK')

def compare(exe):
    from PyInstaller.archive.readers import CArchiveReader
    import random
    archive=CArchiveReader(exe).open_embedded_archive('PYZ.pyz')
    prior={'__file__':e.__file__}
    exec(archive.extract('engine'),prior)
    rng=random.Random(6920)
    results=Counter()
    for i in range(120):
        seat=i%3
        n=rng.randint(2,6)
        k=rng.randint(2,7)
        r=rng.randint(1,k-1)
        deal=rng.sample(list(DECK.elements()),n+k)
        hand=sorted(deal[:n])
        pool=sorted(deal[n:])
        bar=counts(pool)
        moves=list(map(list,legal(tuple(hand),())))
        if hand in moves or len(moves)<2:
            continue
        pools=late_pools(DECK-Counter(hand),bar,(k-r,r))
        if len(pools)!=1:
            continue
        result=evaluate(hand,moves,seat,[],[],pools,r)
        if result is None:
            results['timeout']+=1
            continue
        wins,total=result
        kwargs=dict(bar=bar,remaining=(k-r,r))
        old=prior['suggest'](hand,[],[],seat,**kwargs)
        new=suggest(hand,[],[],seat,**kwargs)
        a,b=[wins[moves.index(cards(m))] for m in (old,new)]
        results['tested']+=1
        results['higher']+=b>a
        results['lower']+=a>b
        results['all_before']+=a==total
        results['all_after']+=b==total
    print(results)

if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        compare(sys.argv[1])
