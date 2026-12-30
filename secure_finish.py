"""Bounded public-information proof. A timeout or an unknown line never proves a win."""
from collections import defaultdict
from copy import copy
from functools import lru_cache
from time import perf_counter

from endgame import allocations, legal, remove


def prove(plan,deadline,stop):
    info,seat,pools,sizes,base,values=plan
    landlord=(-seat)%3
    moves=info.legal_actions
    hand=tuple(info.player_hand_cards)
    known=tuple(info.three_landlord_cards or ())
    if sum(sizes)>11 or len(hand)+sum(sizes)>17 or len(hand)>10:
        return None

    def check():
        if stop.is_set() or perf_counter()>=deadline:
            raise TimeoutError

    @lru_cache(12000)
    def solve(own,worlds,actor,previous,last):
        check()
        target=last or previous
        if actor==0:
            # One decision for every allocation consistent with the same
            # observed actions. No lookahead into the actual hidden hands.
            for move in legal(own,target):
                if len(move)==len(own) or solve(remove(own,move),worlds,1,last,move):
                    return True
            return False
        branches=defaultdict(set)
        for pair in worlds:
            check()
            cards=pair[actor-1]
            for move in legal(cards,target):
                if len(move)==len(cards):
                    if not seat or actor==landlord:
                        return False
                    continue
                rest=remove(cards,move)
                branches[move].add((rest,pair[1]) if actor==1 else (pair[0],rest))
        # Even a teammate taking an unexpected legal action must be safe.
        return all(solve(own,frozenset(pairs),(actor+1)%3,last,move)
                   for move,pairs in branches.items())

    try:
        worlds=set()
        for right,left,_ in allocations(pools,sizes[1],seat,known):
            check()
            worlds.add((right,left))
        if not worlds:
            return None
        worlds=frozenset(worlds)
        last=tuple(info.card_play_action_seq[-1])
        for j in sorted(range(len(moves)),key=lambda j:(j!=base,-values[j])):
            check()
            move=tuple(moves[j])
            if len(move)==len(hand) or solve(remove(hand,move),worlds,1,last,move):
                check()
                return j,len(worlds)
    except TimeoutError:
        return None
    finally:
        solve.cache_clear()
    return None


def safe_replies(info,seat,sizes):
    """Exclude only moves that let the next enemy win in every possible deal."""
    if seat==1 or sizes[1]!=1:
        return None
    right,left=info.card_play_action_seq[-2:]
    # At landlord_up the next player is the landlord. An unplayed bottom
    # card fixes their last rank. Otherwise use the lowest possible rank.
    known=info.three_landlord_cards if seat==2 else ()
    lowest=min(known or info.other_hand_cards)
    keep=[]
    for j,move in enumerate(info.legal_actions):
        if move and len(move)==len(info.player_hand_cards):
            keep.append(j)
            continue
        if not move and right and not left:
            continue
        target=move or left
        if len(target)!=1 or target[0]>=lowest:
            keep.append(j)
    if not keep and right and not left:
        # Still intercept instead of handing back a free lead.
        keep=[j for j,m in enumerate(info.legal_actions) if m]
    return keep if keep and len(keep)<len(info.legal_actions) else None


def take_control(plan):
    info,seat,pools,sizes,base,values=plan
    keep=safe_replies(info,seat,sizes)
    if not keep:
        return plan
    restricted=copy(info)
    restricted.legal_actions=[info.legal_actions[i] for i in keep]
    pick=keep.index(base) if base in keep else max(range(len(keep)),key=lambda i:values[keep[i]])
    return restricted,seat,pools,sizes,pick,values[keep]
