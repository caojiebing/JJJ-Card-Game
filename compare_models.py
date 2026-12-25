"""Offline paired evaluation. No replacement of bundled WP weights."""
from pathlib import Path
from random import Random
from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np
import engine
from prepare import read_weights


def load_candidate(directory,role):
    params=read_weights(directory/(role+'.ckpt'))
    reference=engine.weights(role)
    if (set(params)!=set(reference) or any(w.shape!=reference[k].shape or
                                          not np.isfinite(w).all() for k,w in params.items())):
        raise ValueError('Incompatible DouZero weights: '+role)
    return params


def play(deck,models):
    game=engine.GameEnv(None)
    game.card_play_init(dict(landlord=sorted(deck[:20]),landlord_down=sorted(deck[20:37]),
                             landlord_up=sorted(deck[37:]),three_landlord_cards=sorted(deck[17:20])))
    with patch.object(engine,'weights',models.__getitem__):
        while not game.game_over:
            info=game.game_infoset
            role=info.player_position
            moves=info.legal_actions
            idx=0 if len(moves)==1 else int(np.argmax(engine.scores(role,engine.get_obs(info))))
            game.players=[role]
            game.step(None,moves[idx])
    return game.winner=='landlord'


def evaluate(directory,count,seed):
    roles=engine.ROLES
    wp={p:engine.weights(p) for p in roles}
    adp={p:load_candidate(directory,p) for p in roles}
    rng=Random(seed)
    results={p:[0,0,0,0] for p in roles}
    for _ in range(count):
        deck=list(engine.DECK.elements())
        rng.shuffle(deck)
        baseline=play(deck,wp)
        for role in roles:
            landlord=role=='landlord'
            original=baseline==landlord
            candidate=play(deck,{**wp,role:adp[role]})==landlord
            delta=[original,candidate,candidate and not original,original and not candidate]
            results[role]=[a+b for a,b in zip(results[role],delta)]
    print('seed',seed,'deals',count,'WP wins, ADP wins, ADP gains, ADP losses',results)
    return results


def compare_history(directory,decisions):
    """Replay the exact observed inputs. Agreement counts are not win rates."""
    adp={role:load_candidate(directory,role) for role in engine.ROLES}
    seen=set()
    for t in reversed(decisions):
        key=t.get('session'),t['deal'],t['turn']
        if key in seen or t['event']!='decision':
            continue
        seen.add(key)
        if not t.get('reliable') or not t.get('all_scores') or t.get('issue'):
            continue
        args=(*map(engine.cards,t['used_cards']),t['seat'],
              [tuple(map(engine.cards,row)) for row in t['history']],*t['used_counts'])
        bottom=engine.cards(t.get('bottom') or '')
        wp=engine.suggest(*args,bottom=bottom,plan=[])
        with patch.object(engine,'weights',adp.__getitem__):
            candidate=engine.suggest(*args,bottom=bottom,plan=[])
        yield key,wp,candidate


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--deals',type=int,default=100)
    parser.add_argument('--seed',type=int,default=7601)
    parser.add_argument('--log',type=Path)
    args=parser.parse_args()
    if args.log:
        import json
        records=[json.loads(line) for line in args.log.read_text(encoding='utf8').splitlines()]
        results=list(compare_history(args.directory,records))
        print(len(results),'positions, differing moves (deal/turn, WP, ADP):')
        for key,wp,adp in reversed(results):
            if wp!=adp:
                print(key,wp,adp)
    else:
        evaluate(args.directory,args.deals,args.seed)
