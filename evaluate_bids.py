"""Replay three-point auctions over fixed landlord games from benchmark.py.

Keep later bids deterministic. Only the evaluated seat's landlord result is
observed, so a pass or lost auction contributes zero, not a farmer result.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import bidding
import engine as e


def examples(path,profile):
    seen=set()
    with path.open(encoding='utf8') as source:
        profiles=json.loads(next(source))[0]
        index=profiles.index(profile)
        for line in source:
            seed,results=json.loads(line)
            if seed%3:
                continue
            if seed in seen:
                raise ValueError(f'Duplicate seed {seed}')
            seen.add(seed)
            won,units=results[index][:2]
            if won not in (0,1) or units==0 or (units>0)!=bool(won):
                raise ValueError(f'Invalid landlord label {seed}')
            deck=list(e.DECK.elements())
            random.Random(seed).shuffle(deck)
            # Rotate the auction independently of who is evaluated in play.
            prior=(seed//3)%3
            other=[deck[20:37],deck[37:]]
            high=0
            for cards in other[:prior]:
                high=max(high,e.bid_score(cards,high+1))
                if high==3:
                    break
            if high<3:
                yield deck[:17],high+1,other[prior:],units


def compare(rows):
    stats={name:Counter() for name in ('legacy','wp','points','guarded')}
    for hand,floor,following,units in rows:
        for name,row in stats.items():
            row['eligible']+=1
            bid=bidding.choose(hand,floor,name)
            if not bid:
                continue
            row['calls']+=1
            if bid<3 and any(e.bid_score(h,bid+1)>bid for h in following):
                continue
            row['landlord']+=1
            row['wins']+=int(units>0)
            row['net_units']+=bid*units
            row['loss_units']+=max(0,-bid*units)
    if not stats['legacy']['eligible']:
        raise ValueError('No eligible landlord games')
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--profile',default='fpdou')
    args=parser.parse_args()
    print(json.dumps(compare(examples(args.checkpoint,args.profile)),indent=2))
