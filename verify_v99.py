"""Offline checks for paired policy evaluation and history inference."""
from collections import Counter
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import benchmark
import engine as e


def verify():
    info=SimpleNamespace(played_cards={p:[] for p in e.ROLES},
                         num_cards_left_dict=dict(zip(e.ROLES,(20,17,17))),
                         card_play_action_seq=[[],[],[3,4,5,6,7],[],[]])
    info.played_cards['landlord']=list(range(3,8))
    info.num_cards_left_dict['landlord']=15
    hints=e.history_evidence(info,0)
    assert len(hints)==2
    assert 0<e.deal_weight(([4,5,6,7,8],[]),hints)<e.deal_weight(([3,4,5,6,7],[]),hints)
    info.num_cards_left_dict['landlord']=14
    assert not e.history_evidence(info,0)
    info.num_cards_left_dict['landlord']=15
    info.card_play_action_seq.extend([[4],[9],[]])
    info.played_cards['landlord'].append(4)
    info.num_cards_left_dict['landlord']-=1
    info.played_cards['landlord_down']=[9]
    info.num_cards_left_dict['landlord_down']-=1
    hints=e.history_evidence(info,0)
    assert len(hints)==2 and hints[1][4]==Counter([9])
    info.legal_actions=[[3],[4]]
    args=(info,0,[0,1],([5],[6],1),4,100,False,True)
    with patch.object(e,'rollout',side_effect=[1.,-1.,-1.,1.]) as run:
        assert e._trial(*args)==([0.,0.],None,False)
        assert all(call.args[3:5]==([5],[6]) for call in run.call_args_list)
        assert run.call_args_list[-1].kwargs['second']
    with patch.object(e,'rollout',side_effect=[1.,-1.,1.,e.PolicyUnavailable()]):
        assert e._trial(*args)==([1.,-1.],None,True)
    with patch.object(e,'rollout',side_effect=[1.,-1.,1.,TimeoutError()]):
        assert not list(e._ordered_trials([args[3]],info,0,[0,1],4,float('inf'),
                                          Event(),False,None,[1],True))
    for seed in range(3):
        _,pair=benchmark.pair((seed,['fast','fast'],24,2.6))
        assert pair[0][:2]==pair[1][:2]
    print('V9.9 OK')


if __name__=='__main__':
    verify()
