"""Two games per deal. FPDou controls one side, DouZero WP the other."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
import engine as e


def deal(seed):
    deck=list(e.AllEnvCard)
    random.Random(seed).shuffle(deck)
    return dict(landlord=sorted(deck[:20]),landlord_down=sorted(deck[20:37]),
                landlord_up=sorted(deck[37:]),three_landlord_cards=sorted(deck[17:20]))


def play(seed,as_landlord):
    game=e.GameEnv(None)
    game.card_play_init(deal(seed))
    while not game.game_over:
        info=game.game_infoset
        role=info.player_position
        if len(info.legal_actions)==1:
            index=0
        else:
            values=(e.fpdou_policy.scores(info) if (role=='landlord')==as_landlord
                    else e.scores(role,e.get_obs(info)))
            index=int(e.np.argmax(values))
        game.players=[role]
        game.step(None,info.legal_actions[index])
    won=(game.winner=='landlord')==as_landlord
    return (1 if won else -1)*2**game.bomb_num


def pair(seed):
    return seed,play(seed,True),play(seed,False)


def summarize(rows):
    n=len(rows)
    if not n or len(set(r[0] for r in rows))!=n:
        raise ValueError('Empty or duplicate seeds')
    ll=sum(l>0 for _,l,p in rows)
    fm=sum(p>0 for _,l,p in rows)
    both=sum(l>0 and p>0 for _,l,p in rows)
    return dict(deals=n,landlord=ll,farmers=fm,both=both,neither=n-ll-fm+both,
                units=sum(l+p for _,l,p in rows),wp=(ll+fm)/(2*n))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',type=int,default=810000)
    parser.add_argument('--deals',type=int,default=10000)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    seeds=range(args.start,args.start+args.deals)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(pair,seeds,chunksize=4))
    result=summarize(rows)
    args.output.write_text(json.dumps(rows),encoding='utf8')
    print(json.dumps(result))
