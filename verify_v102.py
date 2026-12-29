"""Check trick ownership and late policy decisions against a full game tree."""
from functools import lru_cache
from itertools import combinations
from random import Random
from threading import Event
from unittest.mock import patch

import benchmark
import engine as e
from control import block, exposed, guards
from verify_endgame import counts


def reference(hand,moves,seat,pool,size):
    # Independent traversal: use the two preceding actions rather than owner
    # state and enumerate physical cards without merging duplicate ranks.
    @lru_cache(None)
    def solve(hands,actor,right,left):
        want=(actor+seat)%3==0
        for move in e.legal(hands[actor],left or right):
            if len(move)==len(hands[actor]):
                return want
            updated=list(hands)
            updated[actor]=e.remove(hands[actor],move)
            if solve(tuple(updated),(actor+1)%3,left,move)==want:
                return want
        return not want

    wins=[0]*len(moves)
    for indices in combinations(range(len(pool)),size):
        right=tuple(pool[i] for i in indices)
        left=e.remove(tuple(pool),right)
        for i,m in enumerate(moves):
            hands=(e.remove(tuple(hand),tuple(m)),right,left)
            wins[i]+=solve(hands,1,(),tuple(m))==(seat==0)
    solve.cache_clear()
    return wins


def check():
    history=[[],[]]
    assert exposed(0,history,[6],[7],[3,4])
    assert not exposed(0,history,[8],[7],[3,4])
    assert exposed(0,history,[4,4,4],[8,8,8],[3,4])
    assert exposed(2,history,[4,4,4,5],[6,8,8,8],[9])
    assert not exposed(2,history,[9],[4,5],[10])
    assert exposed(1,history,[6],[3,4],[7])
    assert not exposed(1,history,[6],[3,9],[7])
    assert exposed(2,[[3],[]],[],[4,4],[8])
    assert not exposed(1,[[3],[]],[],[4,4],[8])
    assert exposed(1,[[],[14]],[],[3,4],[5,5])
    moves=[[3],[8],[7,7],[9,9,9]]
    assert list(guards(moves,[1,.9,.8,.1],(3,7),0))==[3,0]
    hand=[3,5,8,10]
    assert block(hand,moves[:2],[.3,.31],[.6,.1],None)==1
    assert block(hand,moves[:2],[.3,.29],[.6,.1],None) is None
    assert block(hand,moves[:2],[.3,.31],[.6,.1],[9,8]) is None
    assert block([3,8,8],moves[:2],[.3,.31],[.6,.1],None) is None
    rng=Random(102)
    checked=0
    for i in range(30):
        d=rng.sample(list(e.DECK.elements()),10)
        h,pool=sorted(d[:4]),sorted(d[4:])
        seat=i%3
        plans=[]
        e.suggest(h,[],[],seat,bar=counts(pool),remaining=(4,2),plan=plans)
        if not plans or len(plans[0][2])!=1:
            continue
        plan=plans[0]
        actions=plan[0].legal_actions
        wins=reference(h,actions,seat,pool,2)
        report={}
        move,_=e.deepen(plan,2,Event(),report,profile='control')
        assert [w for _,w in report['wins']]==wins
        assert wins[actions.index(e.cards(move))]==max(wins)
        checked+=1
    assert checked>=12
    h=e.cards('34578')
    pool=e.cards('346789TJQKA')
    plans=[]
    e.suggest(h,[],[],0,bar=counts(pool),remaining=(10,1),plan=plans)
    plan=plans[0]
    trace={}
    e.deepen(plan,2,Event(),trace,profile='control')
    assert trace['reason']=='endgame' and trace['total']==11,trace
    with patch.object(e,'evaluate',return_value=None),patch.object(e,'_ordered_trials',return_value=[]):
        trace={}
        answer,_=e.deepen(plan,2,Event(),trace,profile='control')
        assert trace['reason']=='incomplete' and answer==trace['base']
    # Regressions from the 16-card test set. Check all 11 physical placements
    # of the last single, not just the allocation that inspired the position.
    for seat,hand,unknown,sizes,prior,expected in [
        (0,'55792','33468TTQQK2',(10,1),'2',5),
        (1,'356KK','3445888TTJA',(1,10),'K K',10),
    ]:
        h,pool=e.cards(hand),e.cards(unknown)
        plans=[]
        e.suggest(h,[],[],seat,bar=counts(pool),remaining=sizes,plan=plans)
        trace={}
        answer,_=e.deepen(plans[0],2,Event(),trace,profile='control')
        wins=dict(trace['wins'])
        assert trace['total']==11 and wins[answer]==expected>wins[prior]
        assert list(wins.values())==reference(h,plans[0][0].legal_actions,seat,pool,sizes[1])
    print('V10.2 OK',checked,'independent trees')


if __name__=='__main__':
    check()
