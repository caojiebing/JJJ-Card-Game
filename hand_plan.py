"""Minimum free leads for a multiset of ranks, without assuming future control."""
from collections import Counter
from time import perf_counter

from endgame import legal
from douzero.env.game import bombs


def plans(hand,moves,deadline,stop):
    # One four-bit digit per rank. The high bit detects borrow when a move
    # needs more copies than remain. Counts are always in the range 0..4.
    counts=Counter(hand)
    units={rank:1<<(4*i) for i,rank in enumerate(counts)}
    guard=8*sum(units.values())
    def pack(cards):
        return sum(units[c] for c in cards)

    def check():
        if stop.is_set() or perf_counter()>=deadline:
            raise TimeoutError

    check()
    full=pack(hand)
    options={unit:[] for unit in units.values()}
    for move in legal(tuple(hand),()):
        code=pack(move)
        for rank in set(move):
            options[units[rank]].append(code)
    # Every partition must contain a group using the rarest remaining rank.
    order=sorted(options,key=lambda u:len(options[u]))
    cache={0:0}

    def turns(state):
        if state in cache:
            return cache[state]
        check()
        pivot=next(u for u in order if state & (7*u))
        best=21
        for code in options[pivot]:
            rest=state-code
            if not rest:
                best=1
                break
            if not rest & guard:
                best=min(best,1+turns(rest))
        cache[state]=best
        return best

    costs={}
    for j,move in enumerate(moves):
        if not move:
            continue
        check()
        used=Counter(move)
        split=sum(counts[r]==4 and n<4 for r,n in used.items())
        split+=bool(counts[20] and counts[30] and (20 in used)!=(30 in used))
        spent=used[14]+2*used[17]+3*used[20]+4*used[30]
        # An isolated response taken out of a pair/triple can lose control
        # even when the remainder looks compact as a free lead.
        broken=int(len(move)<=2 and counts[move[0]]>len(move))
        costs[j]=(turns(full-pack(move)),split,broken,spent)
    check()
    return costs


def nominate(moves,base,values,costs):
    if not moves[base] or moves[base] in bombs:
        return None
    # Let the rollout compare a structural alternative, never force it.
    return min((j for j in costs if moves[j] not in bombs and costs[j]<costs[base]
                and costs[j][1]<=costs[base][1] and costs[j][2]<=costs[base][2]
                and values[j]>=values[base]-.15),
               key=lambda j:(costs[j],-values[j]),default=None)


def prefer(moves,choices,costs,means,payoff):
    base=choices[0]
    if base not in costs or moves[base] in bombs or costs[base][0]<=1:
        return None
    best=max(means)
    eligible=[k for k,j in enumerate(choices) if j in costs and moves[j] not in bombs
              and costs[j]<costs[base] and costs[j][1]<=costs[base][1] and costs[j][2]<=costs[base][2]
              and means[k]>=means[0] and means[k]>=best-.015 and payoff[k]>=payoff[0]]
    return min(eligible,key=lambda k:(costs[choices[k]],-means[k]),default=None)
