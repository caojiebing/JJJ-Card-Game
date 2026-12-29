"""Fixed pre-turn records, tendency boundaries and farmer safety checks."""
import json
from pathlib import Path
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import benchmark
import cooperation as c
import engine as e
import loss_replay


def verify():
    # Opponent passes twice before revealing a bomb. No inference before
    # the reveal, and no dependence on unobserved card allocation.
    info=SimpleNamespace(card_play_action_seq=[[],[],[3],[],[],[4],[],[]],
                         played_cards=dict(zip(e.ROLES,([3,4],[],[]))),
                         num_cards_left_dict=dict(zip(e.ROLES,(18,17,17))))
    assert not c.summary(c.tendencies(info,0,e.ROLES))
    info.card_play_action_seq.extend([[5],[6]*4,[]])
    info.played_cards['landlord'].append(5)
    info.played_cards['landlord_down']=[6]*4
    info.num_cards_left_dict.update(landlord=17,landlord_down=13)
    stats=c.tendencies(info,0,e.ROLES)
    assert stats[1]['saved']==2 and '留炸' in c.summary(stats)
    info.num_cards_left_dict['landlord']=16
    assert not c.tendencies(info,0,e.ROLES)
    assert c.handoff(['3','4'],1,1)
    assert c.handoff(['3','过','4 4'],2,2)
    assert c.handoff(['3','4','过','过','5'],1,3)
    assert not c.handoff(['3','4','5','过','过'],1,3)
    info=SimpleNamespace(player_hand_cards=[3,5,7,10],legal_actions=[[7],[3]],
                         card_play_action_seq=[[],[]])
    args=(info,1,(8,3),[0,1],[.5,.5],[12,12])
    assert c.prefer(*args,None,{0:3,1:10},24)==1
    assert c.prefer(*args,[0,1],{0:3,1:10},24) is None
    assert c.prefer(*args,None,{0:3,1:10},23) is None
    assert c.focus(list(range(6)),[12,0,0,0,0,0],[0,12,12,12,12,12],12,
                   [[3],[],[5],[7]*4,[9],[10]],{2})==[0,1,2,3]
    e._warm_models()
    cases=json.loads(Path('replay105.json').read_text('utf8'))
    for row in cases:
        result=loss_replay.compare(row,Event(),perf_counter()+90,128)
        wins=loss_replay.terminal_wins(row)
        print(row['actual'],result['alternative'],round(result['gap'],3),wins,flush=True)
        assert result['gap']>.10 and result['alternative']!=row['actual']
        if row['seat']==0:
            assert wins['不出']>wins['K']>wins['大王']
            trace={}
            move,_=e.deepen(e.replay_plan(row),2,Event(),trace,profile='team',sample_cap=24)
            assert trace['joker_check'] and trace['finish_sample'] and move!='大王'
        else:
            assert result['alternative']=='A' and wins['A']>=wins['2']
    print('V10.5 OK')


if __name__=='__main__':
    verify()
