"""Offline per-seat mixture fitting on confirmed loss endgames.

Labels are complete weighted endgame analyses, never the fact that the game
was lost. This produces a research report only, not deployed model weights.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import engine as e
from loss_replay import eligible
from win_report import collect

GRID=(0.,.25,.5,.75,1.)


def label(row):
    if (not eligible(row) or not row.get('reliable') or not row.get('matched')
            or row.get('actual')!=row.get('final') or (row.get('response_ms') or 0)<0
            or any(row.get(k) for k in ('gaps','incomplete','transition_conflict','bottom_conflict'))):
        return None
    sizes=row['used_counts'][1]
    hand=e.cards(row['cards'][0])
    if sum(sizes)>8 or len(hand)+sum(sizes)>15:
        return None
    plan=e.replay_plan(row)
    if not plan:
        return None
    info,seat,pools,sizes,_,_=plan
    moves=info.legal_actions
    if row['actual'] not in [e.show(m) or '不出' for m in moves]:
        return None
    result=e.evaluate(hand,moves,seat,*map(e.cards,row['cards'][1:]),pools,sizes[1],
                      seconds=3,known=tuple(info.three_landlord_cards))
    if not result:
        return None
    wins,total=result
    if min(wins)==max(wins):
        return None
    fp=e.average_observations(info,lambda view:e.fpdou_policy.scores(view,info.public_bottom))
    wp=e.average_observations(info,lambda view:e.np.clip(e.scores(view.player_position,e.get_obs(view)),-1,1))
    # Regret relative to the best first action, averaged over physical deals.
    return [(max(wins)-wins[int(e.np.argmax(fp*(1-w)+wp*w))])/total for w in GRID]


def fit(samples):
    report={}
    for seat,role in enumerate(e.ROLES):
        train=[]
        test=[]
        for key,turns in samples[seat].items():
            # All turns from one deal have one vote and stay on the same side.
            group=test if int(sha256(key.encode()).hexdigest(),16)%5==0 else train
            group.append(e.np.mean(turns,axis=0))
        result=report[role]=dict(train_games=len(train),test_games=len(test))
        if not train or not test:
            result['status']='insufficient_data'
            continue
        best=int(e.np.argmin(e.np.mean(train,axis=0)))
        baseline=float(e.np.mean(test,axis=0)[0])
        candidate=float(e.np.mean(test,axis=0)[best])
        result.update(candidate_wp_weight=GRID[best],fp_regret=baseline,held_out_regret=candidate,
                      status='research_only' if candidate<baseline else 'no_gain')
    return report


def train(path):
    with ZipFile(path) as archive:
        deals,marks,skipped=collect(archive)
    samples=[defaultdict(list) for _ in e.ROLES]
    counts=Counter(malformed=skipped)
    for key,deal in deals.items():
        if marks.get(key)!='loss' or not deal['end']:
            continue
        counts['manual_losses']+=1
        for row in deal['turns'].values():
            try:
                if row.get('seat') not in range(3):
                    continue
                regrets=label(row)
            except (ValueError,KeyError,TypeError,IndexError):
                counts['malformed']+=1
                continue
            if regrets is not None:
                samples[row['seat']][key].append(regrets)
                counts['labeled_turns']+=1
    return dict(counts=counts,roles=fit(samples))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    print(json.dumps(train(args.archive),indent=2))
