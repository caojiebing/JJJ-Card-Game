"""Summarize up to three observed turns in simulated WP paths."""
from collections import Counter
from math import sqrt


class Routes:
    def __init__(self):
        self.branches=Counter()
        self.leads=0
        self.turns=0

    def add(self,path,weight=1):
        # Only count a lead when the two players passed and we acted again.
        for i in (3,6):
            if len(path)>i:
                self.turns+=weight
                if path[i-2:i]==['过','过']:
                    self.leads+=weight
        if len(path)>=4:
            self.branches[tuple(path[:7])]+=weight

    def summary(self):
        branch,count=max(self.branches.items(),key=lambda item:(item[1],len(item[0])),
                         default=((),0))
        return dict(path=list(branch),count=count,turns=self.turns,leads=self.leads)


def description(summary):
    path=summary.get('path',[])
    if len(path)<4:
        return ''
    turns=['我'+path[0]]
    for i in (3,6):
        if len(path)>i:
            turns.append(f'右{path[i-2]}、左{path[i-1]}，我{path[i]}')
    return '模拟续打    '+' → '.join(turns)


def prefer(routes,choices,moves,means,payoff,costs):
    """Value initiative only when winning outlook and net value are preserved."""
    base=choices[0]
    if base not in costs or costs[base][0]<=1:
        return None
    def rate(j):
        route=routes[j]
        return route.leads/route.turns if route.turns>=24 else None
    initial=rate(base)
    if initial is None:
        return None
    eligible=[k for k,j in enumerate(choices) if j in costs and moves[j]
              and all(a<=b for a,b in zip(costs[j],costs[base]))
              and means[k]>=max(means)-.01 and means[k]>=means[0] and payoff[k]>=payoff[0]
              and rate(j) is not None and rate(j)>=initial+.20]
    return max(eligible,key=lambda k:rate(choices[k]),default=None)


def settled(totals,squared,n):
    # Require every alternative to trail the initial action on paired deals.
    if n not in (24,48,96) or len(totals)<2:
        return False
    for value,sq in zip(totals[1:],squared[1:]):
        gap=(totals[0]-value)/n
        error=sqrt(max(0.,sq-n*gap*gap)/(n*(n-1)))
        if gap<=.12+3.5*error:
            return False
    return True
