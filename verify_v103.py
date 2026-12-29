"""Check free-lead counts independently of the packed rank representation."""
from functools import lru_cache
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import benchmark as b
import engine as e
import hand_plan as hp


@lru_cache(None)
def exhaustive(hand):
    if not hand:
        return 0
    return 1+min(exhaustive(e.remove(hand,m)) for m in e.legal(hand,()))


def verify():
    stop=Event()
    rng=b.random.Random(103)
    hands=[sorted(rng.sample(list(e.DECK.elements()),rng.randint(5,10))) for _ in range(60)]
    hands+=[e.cards(h) for h in ('33344456','3334445566','3456789TJ','33334455','334455XD')]
    moves_checked=0
    for hand in hands:
        actions=list(map(list,e.legal(tuple(hand),())))
        costs=hp.plans(hand,actions,float('inf'),stop)
        for j,m in enumerate(actions):
            assert costs[j][0]==exhaustive(e.remove(tuple(hand),tuple(m))),(hand,m,costs[j])
            moves_checked+=1
    hand=e.cards('3345689A2XD')
    moves=[[30],[20],[17],[14],[9],[]]
    costs=hp.plans(hand,moves,float('inf'),stop)
    assert costs[0][1]==costs[1][1]==1
    assert costs[4]<costs[3]<costs[2]
    assert hp.nominate(moves,0,[.5]*6,costs)==4
    assert hp.nominate(moves,5,[.5]*6,costs) is None
    assert hp.prefer(moves,[0,4],costs,[.7,.7],[17,17])==1
    assert hp.prefer(moves,[0,4],costs,[.7,.69],[17,17]) is None
    assert hp.prefer(moves,[0,4],costs,[.7,.7],[17,16]) is None
    assert hp.plans(e.cards('3333467'),[[3]],float('inf'),stop)[0][1]==1
    # Seed 340006. Taking K from KK saves a potential turn but gives up
    # the pair. Free-lead compactness alone must not override the single A.
    responses=[[14],[13]]
    split=hp.plans(e.cards('33444559TJQKKA'),responses,float('inf'),stop)
    assert split[1][0]<split[0][0] and split[1][2]==1
    assert hp.nominate(responses,0,[.5,.5],split) is None
    assert hp.prefer(responses,[0,1],split,[.5,.5],[10,10]) is None
    stop.set()
    try:
        hp.plans(hand,moves,float('inf'),stop)
    except TimeoutError:
        pass
    else:
        raise AssertionError('cancel ignored')
    info=SimpleNamespace(card_play_action_seq=[[],[],[6],[],[],[6],[],[]],
                         played_cards=dict(zip(e.ROLES,([6,6],[],[]))),
                         num_cards_left_dict=dict(zip(e.ROLES,(18,17,17))))
    old=e.history_evidence(info,0)
    fresh=e.history_evidence(info,0,streaks=True)
    assert len(old)==2 and len(fresh)==4
    assert 0<e.deal_weight(([9],[4]),fresh)<e.deal_weight(([9],[4]),old)
    assert e.deal_weight(([9,9],[20,30]),fresh)==1
    assert e.deal_weight(([17],[4]),fresh)>e.deal_weight(([9],[4]),fresh)
    info.num_cards_left_dict['landlord']=17
    assert not e.history_evidence(info,0,streaks=True)
    plans=[]
    e.suggest(e.cards('2AAQQJJ843'),[12],[10],0,
              bar=(0,1,1,3,1,1,1,1,3,3,1,1,1,2),remaining=(10,10),plan=plans)
    with patch.object(hp,'plans',side_effect=TimeoutError),patch.object(e,'_ordered_trials',return_value=[]):
        trace={}
        answer,_=e.deepen(plans[0],2,Event(),trace,profile='planning')
        assert trace['planning_timeout'] and answer==trace['base']
    print('V10.3 OK',len(hands),'hands',moves_checked,'moves')


if __name__=='__main__':
    verify()
