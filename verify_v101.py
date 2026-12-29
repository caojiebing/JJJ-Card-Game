"""Deterministic checks for future multipliers and farmer cooperation."""
from types import SimpleNamespace
from threading import Event
import benchmark
import engine as e
import numpy as np
import bidding


def verify():
    info=SimpleNamespace(player_hand_cards=[3]*4,played_cards={r:[] for r in e.ROLES},
                         last_move_dict={r:[] for r in e.ROLES},card_play_action_seq=[[],[]],
                         bomb_num=2,legal_actions=[[3]*4,[]])

    def play(hand,move,right,seat=0):
        info.player_hand_cards=hand
        return e.rollout(info,seat,move,right,[10],8,float('inf'),Event(),points=True)

    # Already played bombs are common to every route. Count the final play too.
    assert list(play([3]*4,[3]*4,[9]))==[1,2]
    assert list(play([20,30],[20,30],[9]))==[1,2]
    assert list(play([3]*4+[5],[3]*4,[20,30]))==[-1,-4]
    assert list(play([3]*4+[5],[3]*4,[20,30],1))==[1,4]
    assert list(play([3,4],[3],[5]))==[-1,-1]

    def choose(means,units,squares=24,n=24,seat=0,sizes=(8,3),finish=True):
        return e.points_choice(info,seat,sizes,[0,1],np.array(means),
                               np.array(units),np.array([0,squares]),n,finish)

    assert choose([-.6,-.61],[-36,-12])==(1,'bomb_value')
    assert choose([-.6,-.61],[-36,-12],n=23) is None
    assert choose([.6,.4],[0,24]) is None
    assert choose([.6,.59],[0,24],squares=600) is None
    info.legal_actions=[[],[3]*4]
    assert choose([.8,.79],[24,48])==(1,'bomb_value')
    assert choose([.8,.79],[24,48],finish=False) is None
    assert choose([.2,.2],[5,29]) is None
    info.card_play_action_seq=[[12],[]]
    assert choose([.8,.79],[24,48],seat=1) is None
    info.legal_actions=[[14],[]]
    info.card_play_action_seq=[[12],[]]
    info.player_hand_cards=[3,5,8,14]
    assert choose([.5,.49],[12,12],seat=1)==(1,'partner_control')
    assert choose([.5,.49],[12,12],seat=1,sizes=(2,3)) is None
    assert choose([.5,.49],[12,12],seat=2) is None
    info.player_hand_cards=[5,5,14]
    assert choose([.5,.49],[12,12],seat=1) is None
    moves=[[14],[5]*3,[9]*3,[7]*4]
    assert list(e.team_candidates(moves,1,(9,3),0,[1,.2,.4,.5],True))==[1,3]
    assert list(e.team_candidates(moves,2,(3,9),0,[1,.2,.4,.5],False))==[1]
    for floor in (1,2,3):
        for hand in ('DX22AAKKQQJJ99887','33445566778899TJK','X2AKQJTT887665433'):
            bid=bidding.recommend(e.cards(hand),floor,points=True)
            assert bid==0 or floor<=bid<=3
    print('V10.1 OK')


if __name__=='__main__':
    verify()
