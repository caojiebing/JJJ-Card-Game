"""Measure completed paired deals with the same positions and warmed workers."""
import sys
from threading import Event
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from random import Random
import numpy as np
import engine as e
from verify_endgame import counts


def positions():
    for seat in range(3):
        plans=[]
        e.suggest(e.cards('2AAQQJJ843'),[12],[10],seat,
                  bar=counts(e.cards('KK337788T3456789JQK2')),remaining=(10,10),plan=plans)
        yield plans[0]


def verify():
    rng=Random(86)
    checked=0
    for _ in range(12):
        deck=list(e.DECK.elements())
        rng.shuffle(deck)
        game=e.GameEnv(None)
        game.card_play_init(dict(landlord=sorted(deck[:20]),landlord_down=sorted(deck[20:37]),
                                 landlord_up=sorted(deck[37:]),three_landlord_cards=sorted(deck[17:20])))
        while not game.game_over:
            state=game.game_infoset
            role=state.player_position
            seq=tuple(map(bytes,state.card_play_action_seq[-15:]))
            ref=e.get_obs(state)
            obs=e._policy_obs(role,state,seq)
            np.testing.assert_array_equal(ref['x_batch'],obs['x_batch'])
            ref_scores=e.scores(role,ref)
            np.testing.assert_array_equal(ref_scores,e.scores(role,obs))
            if 2<=len(state.legal_actions)<=8:
                fast=e.scores(role,obs,small_batch=True)
                if np.count_nonzero(fast>=fast.max()-.0001)==1:
                    assert np.argmax(fast)==np.argmax(ref_scores)
            game.players=[role]
            game.step(None,state.legal_actions[int(np.argmax(ref_scores))])
            checked+=1
    print('Reference observations and scores OK',checked)


def benchmark(workers=None):
    plans=list(positions())
    pool=ProcessPoolExecutor(workers,initializer=e._warm_models) if workers else e.start_workers()
    try:
        e.deepen(plans[-1],1,Event(),{},pool=pool)
        for plan in plans:
            for level in range(1,5):
                t={}
                start=perf_counter()
                result=e.deepen(plan,level,Event(),t,pool=pool)
                elapsed=perf_counter()-start
                assert elapsed<e.LEVELS[level][1]+.35,t
                if t['reason']=='agreement':
                    assert result[0]==t['resnet_move']==t['base'] and t['trials']==0,t
                else:
                    assert t['trials']>=24,t
                print(plan[1],level,round(elapsed,3),t.get('trials'),
                      result[0],t['reason'],flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


if __name__=='__main__':
    verify()
    benchmark(int(sys.argv[1]) if len(sys.argv)>1 else None)
