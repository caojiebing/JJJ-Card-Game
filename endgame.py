"""Bounded double-dummy analysis of late JJ positions using DouZero's rules."""
from collections import Counter
from functools import lru_cache
from math import comb
from time import perf_counter

from douzero.env.game import GameEnv


def deals(pool, right_size):
    """Seats are self, right, left. Count physical splits, including duplicate ranks."""
    # Enumerate rank counts once instead of materializing C(n,k) physical
    # deals. Descending counts keep the original combinations order.
    groups=sorted(Counter(pool).items())

    def split(i,need,remaining,right,left,weight):
        if need<0 or need>remaining:
            return
        if not remaining:
            yield right,left,weight
            return
        rank,n=groups[i]
        for take in range(min(need,n),max(0,need-remaining+n)-1,-1):
            yield from split(i+1,need-take,remaining-n,right+(rank,)*take,
                             left+(rank,)*(n-take),weight*comb(n,take))

    yield from split(0,right_size,len(pool),(),(),1)


def allocations(pools,right_size,seat,known):
    """Place confirmed bottom cards first, then count physical splits of the rest."""
    for pool in pools:
        if Counter(known)-Counter(pool):
            continue
        free=tuple((Counter(pool)-Counter(known)).elements())
        split=right_size-(len(known) if seat==2 else 0)
        if not 0<=split<=len(free):
            continue
        for right,left,weight in deals(free,split):
            if seat==2:
                right=tuple(sorted(right+known))
            elif seat==1:
                left=tuple(sorted(left+known))
            yield right,left,weight


@lru_cache(maxsize=4096)
def legal(hand, target):
    # Only the rank list and the active move affect DouZero's legal actions.
    env=GameEnv(None)
    env.acting_player_position='landlord'
    env.info_sets['landlord'].player_hand_cards=list(hand)
    env.card_play_action_seq=[[],list(target)]
    moves=env.get_legal_card_play_actions()
    return tuple(sorted(set(map(tuple,moves)),key=lambda m:(-len(m),m)))


@lru_cache(maxsize=8192)
def remove(hand, move):
    rest=list(hand)
    for rank in move:
        rest.remove(rank)
    return tuple(rest)


def evaluate(hand, moves, seat, left, right, pools, right_size, seconds=.20, stop=None, known=()):
    """Return weighted wins for every first move, or None on an incomplete search.

    For each allocation, all subsequent players see that allocation. These
    double-dummy outcomes compare actions, not calibrated real-world odds.
    """
    deadline=perf_counter()+seconds
    landlord=(-seat)%3
    owner=2 if left else 1 if right else 0
    target=tuple(left or right)

    def after(hands, player, lead, owner, move):
        following=(player+1)%3
        if move:
            if len(move)==len(hands[player]):
                return player==landlord
            hands=hands[:player]+(remove(hands[player],move),)+hands[player+1:]
            lead,owner=move,player
        elif following==owner:
            lead=()
        return landlord_wins(hands,following,lead,owner)

    @lru_cache(maxsize=24000)
    def landlord_wins(hands, player, lead, owner):
        if perf_counter()>=deadline or (stop and stop.is_set()):
            raise TimeoutError
        options=legal(hands[player],lead)
        want=player==landlord
        if hands[player] in options:
            return want
        for move in options:
            if after(hands,player,lead,owner,move)==want:
                return want
        return not want

    wins=[0]*len(moves)
    total=0
    try:
        for r,l,weight in allocations(pools,right_size,seat,known):
            if perf_counter()>=deadline or (stop and stop.is_set()):
                return None
            hands=(tuple(hand),r,l)
            total+=weight
            for j,move in enumerate(moves):
                if after(hands,0,target,owner,tuple(move))==(seat==0):
                    wins[j]+=weight
        return (wins,total) if total else None
    except TimeoutError:
        return None
    finally:
        landlord_wins.cache_clear()
