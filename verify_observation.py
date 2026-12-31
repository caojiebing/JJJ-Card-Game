"""Validate the state after recognition. An optional log ZIP checks consistency, not pixel accuracy."""
import argparse
from collections import Counter
import json
import random
import sys
from zipfile import ZipFile

from duplicate_benchmark import deal,e
from action_history import ActionTrail,valid_transition
from counter import LocalCounter
from win_report import collect


def check_games(count=60):
    rng=random.Random(4310)
    stats=Counter()
    for seed in range(940000,940000+count):
        game=e.GameEnv(None)
        game.card_play_init(deal(seed))
        previous={}
        histories=[[],[],[]]
        counters=[LocalCounter() for _ in e.ROLES]
        while not game.game_over:
            info=game.game_infoset
            seat=e.ROLES.index(info.player_position)
            right,left=([[],[]]+info.card_play_action_seq)[-2:]
            current=(info.player_hand_cards,left,right)
            sizes=tuple(info.num_cards_left_dict[e.ROLES[i]] for i in (seat-1,(seat+1)%3))
            if seat in previous:
                last,old_sizes=previous[seat]
                rows=ActionTrail().build(last,current,old_sizes)
                assert valid_transition(last,rows,current),(seed,last,rows,current)
                histories[seat].extend(rows)
            history=histories[seat]
            actual=[m for row in history for m in row]+[right,left]
            assert actual[2-seat:]==info.card_play_action_seq
            previous[seat]=(current,sizes)
            bar=Counter(info.other_hand_cards)
            expected=(bar[20]+bar[30],)+tuple(bar[x] for x in e.BAR_RANKS)
            counter=counters[seat]
            for observed in (sizes,sizes,(None,sizes[1])):
                counter.record(seat,history,current,observed)
                assert counter.sizes==sizes and counter.counts==expected and not counter.estimated
            for observed,gap in (((sizes[0]+1,sizes[1]),False),(sizes,True)):
                counter.record(seat,history,current,observed,gap)
                assert counter.estimated and not counter.sizes
            counter.record(seat,history,current,sizes)
            assert counter.sizes==sizes and not counter.issue
            stats[info.player_position]+=1
            game.players=[info.player_position]
            game.step(None,rng.choice(info.legal_actions))
    return stats


def check_glyphs():
    # Test rank templates and the two joker colors, not full screenshots.
    import cv2
    from vision import identify

    tested=0
    with e.np.load(e.DATA/'glyphs.npz') as masks:
        for name,mask in masks.items():
            for scale in (.8,1.,1.25):
                image=cv2.resize(mask,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                for red in (False,True) if name.startswith('W') else (False,):
                    expected=('D' if red else 'X') if name.startswith('W') else name[0]
                    assert identify(image,red)==expected,(name,scale,red)
                    tested+=1
    assert tested
    return tested


def recorded_checks():
    for row in json.loads((e.DATA.parent/'replay105.json').read_text(encoding='utf8')):
        counter=LocalCounter()
        history=[tuple(map(e.cards,t)) for t in row['history']]
        current=tuple(map(e.cards,row['cards']))
        bar,sizes=row['used_counts']
        counter.record(row['seat'],history,current,sizes)
        assert not counter.issue and tuple(bar)==counter.counts
        assert tuple(e.cards(row['actual'])) in e.ordered_actions(
            tuple(current[0]),tuple(current[1] or current[2]))


def inspect_logs(path):
    with ZipFile(path) as archive:
        deals,_,skipped=collect(archive)
    counts=Counter(skipped_lines=skipped)
    for deal_data in deals.values():
        for row in deal_data['turns'].values():
            if not row.get('cards') or row.get('seat') not in range(3):
                continue
            counts['positions']+=1
            if row.get('history') is None or not row.get('used_counts'):
                counts['missing_history_or_counts']+=1
                continue
            counts['bottom_missing']+=not row.get('bottom')
            counts['bottom_conflict']+=bool(row.get('bottom_conflict'))
            counts['history_flag']+=any(row.get(k) for k in ('issue','gaps','incomplete','transition_conflict'))
            try:
                history=[tuple(map(e.cards,t)) for t in row['history']]
                current=tuple(map(e.cards,row['cards']))
                bar,sizes=row['used_counts']
                counter=LocalCounter()
                counter.record(row['seat'],history,current,sizes)
                counts['count_mismatch']+=bool(counter.issue or not bar or tuple(bar)!=counter.counts)
                if row.get('actual'):
                    h,l,r=current
                    counts['illegal_actual']+=tuple(e.cards(row['actual']) if row['actual']!='不出' else []) not in e.ordered_actions(tuple(h),tuple(l or r))
            except (ValueError,TypeError,IndexError,KeyError):
                counts['malformed']+=1
    return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive')
    args=parser.parse_args()
    if args.archive:
        print(json.dumps(inspect_logs(args.archive)))
    else:
        recorded_checks()
        print(json.dumps(check_games()))
        if sys.platform=='win32':
            print('Scaled glyph checks',check_glyphs())
