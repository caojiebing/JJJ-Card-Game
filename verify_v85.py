"""Offline checks and reproducible paired policy experiments for V8.5."""
from collections import Counter
from random import Random
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import engine as e
from engine import cards
from verify_endgame import counts


def games(count,seed):
    rng=Random(seed)
    for _ in range(count):
        d=list(e.DECK.elements())
        rng.shuffle(d)
        game=e.GameEnv(None)
        game.card_play_init(dict(landlord=sorted(d[:20]),landlord_down=sorted(d[20:37]),
                                 landlord_up=sorted(d[37:]),three_landlord_cards=sorted(d[17:20])))
        actions=[]
        while not game.game_over:
            info=game.game_infoset
            moves=info.legal_actions
            idx=0 if len(moves)==1 else int(np.argmax(e.scores(info.player_position,e.get_obs(info))))
            actions.append(moves[idx])
            game.players=[info.player_position]
            game.step(None,moves[idx])
        yield d,actions,game.winner=='landlord'


def positions(deck,actions):
    hands=[sorted(deck[:20]),sorted(deck[20:37]),sorted(deck[37:])]
    seq=[]
    for i,move in enumerate(actions):
        seat=i%3
        hand,right,left=hands[seat:]+hands[:seat]
        if i>=5 and min(len(left),len(right))>2 and len(left)+len(right)>10:
            padded=[[]]*((2-i)%3)+seq
            history=[padded[k:k+3] for k in range(0,len(padded)-2,3)]
            plans=[]
            e.suggest(hand.copy(),seq[-1],seq[-2],seat,history,counts(right+left),
                      (len(left),len(right)),plan=plans,bottom=sorted(deck[17:20]))
            if plans and e.pass_evidence(plans[0][0],seat):
                yield plans[0],right.copy(),left.copy()
        seq.append(move)
        for rank in move:
            hand.remove(rank)


def compare(dataset):
    from PyInstaller.archive.readers import CArchiveReader
    archive=CArchiveReader('dist/JJAdvisor-v8.4.exe').open_embedded_archive('PYZ.pyz')
    old={'__file__':e.__file__}
    exec(archive.extract('engine'),old)
    results=Counter()
    for d,actions,won in dataset:
        if old['bid_score'](d[:17],1):
            results['old_bids']+=1
            results['old_bid_wins']+=won
        if e.bid_score(d[:17],1):
            results['bids']+=1
            results['bid_wins']+=won
        # One observation per deal. Only the evaluator sees the true split.
        row=next(positions(d,actions),None)
        if not row:
            continue
        plan,right,left=row
        info,seat,pools,sizes,_,_=plan
        evidence=e.pass_evidence(info,seat)
        known=tuple(info.three_landlord_cards)
        rows=list(e.sampled_deals(pools,sizes,seat,known,128))
        x=np.array([np.bincount(r,minlength=31) for r,l,_ in rows])
        w=[e.deal_weight((r,l),evidence) for r,l,_ in rows]
        actual=np.bincount(right,minlength=31)
        results['deals']+=1
        results['uniform_error']+=float(np.square(x.mean(axis=0)-actual).sum())
        results['guided_error']+=float(np.square(np.average(x,axis=0,weights=w)-actual).sum())
    print(results)


def verify():
    from decision_log import loss_review
    info=SimpleNamespace(played_cards={p:[] for p in e.ROLES},
                         num_cards_left_dict=dict(zip(e.ROLES,(20,17,17))),
                         card_play_action_seq=[[],[],[10],[],[]])
    evidence=e.pass_evidence(info,0)
    assert {item[0] for item in evidence}=={0,1}
    assert e.pass_evidence(info,1)==((1,10,1,Counter()),)
    assert e.pass_evidence(info,2)==((0,10,1,Counter()),)
    info.card_play_action_seq=[[],[],[10],[],[],[5],[11],[]]
    assert (0,10,1,Counter([11])) in e.pass_evidence(info,0)
    info.num_cards_left_dict['landlord']-=1
    assert not e.pass_evidence(info,0)
    hint=((0,10,1,Counter()),)
    assert e.deal_weight(([11,11],[3]),hint)==1
    assert 0<e.deal_weight(([11,12],[3]),hint)<e.deal_weight(([11,3],[12]),hint)<1
    pool=tuple(cards('3456789TJKQA2'))
    rows=list(e.sampled_deals([pool],(6,7),2,(17,),100,hint))
    assert all(17 in r and len(r)==7 and sorted(r+l)==list(pool) for r,l,_ in rows)
    moves=[[3],[8],[14],[4,4],[9,9]]
    values=[0,1,0,.5,.2]
    assert list(e.tactical_choices(moves,1,(10,1),1,values))==[0]
    assert list(e.tactical_choices(moves,1,(10,2),1,values))==[3]
    assert list(e.tactical_choices(moves,0,(10,1),1,values))==[3,2]
    assert list(e.tactical_choices(moves,2,(10,2),3,values))==[1,4]
    for minimum in (1,2,3):
        assert e.bid_score(cards('DX22AAKKQQJJ99887'),minimum)==3
        assert e.bid_score(cards('33445566778899TJK'),minimum)==0
    assert e.bid_score(cards('334445777889TQAA2'),1)==0
    rows=[dict(actual='4',analysis=dict(event=event,reason='improved',
                means=[('4',.1),('8',.5)])) for event in ('cancel','search')]
    loss_review(rows)
    assert 'loss_alternative' not in rows[0] and rows[1]['loss_alternative']=='8'
    plans=[]
    e.suggest(cards('3489TJQKA'),[],[],1,bar=counts(cards('3456789TJQK')),remaining=(10,1),plan=plans)
    trace={}
    with patch('engine.rollout',return_value=0.):
        e.deepen(plans[0],2,Event(),trace)
    assert '3' in trace['candidates'] and trace['covered']==trace['possible']==11
    print('V8.5 OK')


if __name__=='__main__':
    verify()
    if '--compare' in sys.argv:
        compare(games(500,8503))
