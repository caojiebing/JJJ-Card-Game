"""Short-seat threats using only the public move and each simulated deal."""
from functools import lru_cache
from collections import Counter
from math import comb
from endgame import legal, remove
from douzero.env.game import bombs
from douzero.env.move_detector import get_move_type


@lru_cache(8192)
def can_finish(hand,target):
    return hand in legal(hand,target)


def exposed(seat,history,move,right,left):
    """Can the enemy go out on the current trick without our partner being
    able to intervene? Two passes restore the original leader's free lead.
    """
    previous,last=history[-2:]
    target=tuple(move or last)
    if seat!=1 and len(right)<=5 and can_finish(tuple(right),target):
        return True
    if seat==2 or len(left)>5 or not target:
        return False
    # If we pass and right passes, left regains the lead.
    after_pass=target if move else ()
    if not can_finish(tuple(left),after_pass):
        return False
    if seat==0:
        return True
    # Right is our partner. Give them credit for a legal rescue, including
    # a finishing response. Never consult the actual hidden allocation.
    for reply in legal(tuple(right),target):
        if reply and (len(reply)==len(right) or not can_finish(tuple(left),reply)):
            return False
    return True


def short_exit_rates(seat,history,moves,pools,sizes,known):
    """Uniform physical splits for one short enemy. Count only legal finishes.

    A farmer playing before their partner needs a simulated rescue response.
    Two short enemies need joint probabilities. Keep sampling both cases.
    """
    left,right=sizes
    if seat==1 or (not seat and left<=5 and right<=5):
        return None
    on_right=seat==2 or right<=5
    size=right if on_right else left
    if size not in (3,4,5):
        return None
    hits=[0]*len(moves)
    total=0
    fixed=Counter(known)
    for pool in pools:
        counts=Counter(pool)
        if fixed-counts or len(known)>size:
            continue
        free=counts-fixed
        total+=comb(len(pool)-len(known),size-len(known))
        for hand in finishing_hands(counts,size):
            need=Counter(hand)
            if fixed-need:
                continue
            weight=1
            for rank,n in (need-fixed).items():
                weight*=comb(free[rank],n)
            for k,move in enumerate(moves):
                target=tuple(move or history[-1])
                if not on_right:
                    if not target:
                        continue
                    target=tuple(move)
                if can_finish(hand,target):
                    hits[k]+=weight
    return [n/total for n in hits] if total else None


def finishing_hands(counts,size):
    for rank,n in counts.items():
        if n>=3:
            if size==3:
                yield (rank,)*3
            else:
                if size==4 and n==4:
                    yield (rank,)*4
                for wing,m in counts.items():
                    if wing!=rank and m>=size-3:
                        yield tuple(sorted((rank,)*3+(wing,)*(size-3)))
        if size==5 and rank<=10 and all(counts[r] for r in range(rank,rank+5)):
            yield tuple(range(rank,rank+5))


def guards(moves,values,sizes,seat):
    threats=set(sizes if not seat else [sizes[seat-1]])
    for size in sorted(threats & {3,4,5}):
        same=[j for j,m in enumerate(moves) if len(m)==size and m not in bombs]
        if same:
            yield max(same,key=lambda j:(get_move_type(moves[j])['rank'],values[j]))
        if [] not in moves:
            safe=[j for j,m in enumerate(moves) if len(m) not in threats and m not in bombs]
            if safe:
                yield max(safe,key=lambda j:values[j])


def block(hand,moves,means,risk,payoff):
    """Only break a close comparison. Do not spend a bomb or sacrifice a finish."""
    if risk[0]<.20 or moves[0] in bombs:
        return None
    if moves[0]:
        rest=remove(tuple(hand),tuple(moves[0]))
        if rest and can_finish(rest,()):
            return None
    eligible=[k for k,m in enumerate(moves) if m and m not in bombs
              and risk[k]<=risk[0]-.20 and means[k]>=max(means)-.02
              and means[k]>=means[0] and (payoff is None or payoff[k]>=payoff[0])]
    return min(eligible,key=lambda k:(risk[k],-means[k]),default=None)
