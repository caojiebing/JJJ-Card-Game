"""Pre-deal WP estimate. The only auction observation is the enabled bid floor."""
from collections import Counter
from functools import lru_cache
import json
import math
from engine import DATA, bid_score


def features(hand,minimum):
    n=Counter(hand)
    groups=[sum(count==k for count in n.values()) for k in (2,3,4)]
    runs=[]
    for copies in (1,2):
        run=best=0
        for rank in range(3,15):
            run=run+1 if n[rank]>=copies else 0
            best=max(best,run)
        runs.append(best if best>=(5 if copies==1 else 3) else 0)
    return [1,n[30],n[20],n[30]*n[20],n[17],n[14],n[13],n[12],*groups,
            sum(rank<=10 and count==1 for rank,count in n.items()),*runs,
            int(minimum>=2),int(minimum>=3)]


@lru_cache(1)
def coefficients():
    weights=json.loads((DATA/'bid100.json').read_text('utf8'))
    if len(weights)!=16 or not all(math.isfinite(x) for x in weights):
        raise ValueError('Invalid bid model')
    return weights


def probability(hand,minimum,weights):
    z=sum(a*b for a,b in zip(features(hand,minimum),weights))
    return 1/(1+math.exp(-z))


def recommend(hand,minimum,trace=None,*,points=False,guarded=False):
    legacy=bid_score(hand,minimum)
    try:
        p=probability(hand,minimum,coefficients())
    except (OSError,ValueError,TypeError,OverflowError):
        if trace is not None:
            trace['bid_fallback']=True
        return legacy
    thresholds=(.50,.53,.56) if points else (.52,.60,.70)
    if guarded:
        # Require more evidence to raise against an existing bid. Keep the
        # original single-point cutoff when opening an auction.
        thresholds=(.52,.60+.025*(minimum-1),.70+.025*(minimum-1))
    score=sum(p>=cutoff for cutoff in thresholds)
    if trace is not None:
        trace.update(prior_high=minimum-1,bid_wp=round(p,4),legacy_bid=legacy)
    return score if score>=minimum else 0


def choose(hand,minimum,policy,trace=None):
    """Keep auction risk independent from the play-search configuration."""
    if trace is not None:
        trace['bid_policy']=policy
    if policy=='legacy':
        return bid_score(hand,minimum)
    if policy not in ('wp','points','guarded'):
        raise ValueError('Unknown bid policy')
    return recommend(hand,minimum,trace,points=policy=='points',guarded=policy=='guarded')
