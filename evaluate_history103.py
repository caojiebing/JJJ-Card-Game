"""Paired rank-count prediction error on the first repeated pass per deal."""
import json
from pathlib import Path
from types import SimpleNamespace
import benchmark as b
import engine as e
import numpy as np


def compare(deck,actions):
    hands=[sorted(deck[:20]),sorted(deck[20:37]),sorted(deck[37:])]
    played={r:[] for r in e.ROLES}
    for i,move in enumerate(actions):
        seat=i%3
        right,left=hands[(seat+1)%3],hands[seat-1]
        if i>=5 and min(len(left),len(right))>2 and len(left)+len(right)>10:
            info=SimpleNamespace(card_play_action_seq=[[]]*((2-i)%3)+actions[:i],
                                 played_cards=played,num_cards_left_dict=dict(zip(e.ROLES,map(len,hands))))
            old=e.history_evidence(info,seat)
            new=e.history_evidence(info,seat,streaks=True)
            if old!=new:
                known=tuple((b.Counter(deck[17:20])-b.Counter(played['landlord'])).elements()) if seat else ()
                rows=list(e.sampled_deals([sorted(left+right)],(len(left),len(right)),seat,known,128))
                samples=np.array([np.bincount(r,minlength=31) for r,l,_ in rows])
                actual=np.bincount(right,minlength=31)
                errors=[]
                for hints in (old,new):
                    weights=[e.deal_weight((r,l),hints) for r,l,_ in rows]
                    errors.append(np.square(np.average(samples,axis=0,weights=weights)-actual).sum())
                return errors
        played[e.ROLES[seat]].extend(move)
        for rank in move:
            hands[seat].remove(rank)


if __name__=='__main__':
    rows=[compare(*json.loads(line)[:2]) for line in Path('build/sim85.jsonl').read_text().splitlines()]
    errors=np.asarray([r for r in rows if r])
    print('deals, changed, mean squared rank errors',len(rows),len(errors),errors.mean(axis=0))
