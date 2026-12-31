"""Public opponent tendencies and paired farmer handoffs."""
from douzero.env.game import bombs
from endgame import allocations, legal, remove


def tendencies(info,seat,roles):
    if any(len(info.played_cards[p])+info.num_cards_left_dict[p]!=(20 if i==0 else 17)
           for i,p in enumerate(roles)):
        return {}
    # Walk backwards: only a subsequently revealed bomb proves it was held
    # during a pass. Earlier passes must have faced a beatable enemy play.
    seq=info.card_play_action_seq
    revealed=[[],[],[]]
    stats={}
    for i in reversed(range(1,len(seq))):
        actor=(i+1)%3
        if not actor or ((seat+actor)%3==0)==(seat==0):
            continue
        move=seq[i]
        if move in bombs:
            revealed[actor].append(tuple(move))
        j=i-1 if seq[i-1] else i-2
        if j<0 or not seq[j] or ((seat+actor)%3==0)==((seat+j+1)%3==0):
            continue
        row=stats.setdefault(actor,dict(faced=0,answered=0,saved=0))
        row['faced']+=1
        row['answered']+=int(bool(move))
        if not move and any(b in legal(b,tuple(seq[j])) for b in revealed[actor]):
            row['saved']+=1
    for row in stats.values():
        n=row['faced']
        rate=row['answered']/n
        row['style']=('留炸' if row['saved']>=2 else '样本不足' if n<5 else
                      '积极接牌' if rate>=.7 else '较少接牌' if rate<=.3 else '平稳')
    return stats


def summary(stats):
    return '    '.join(f"{'右家' if int(i)==1 else '左家'} {s['style']}（{s['answered']}/{s['faced']}）"
                       for i,s in stats.items() if s['style']!='样本不足')


def handoff(path,seat,remaining):
    # A farmer succeeds if the partner actually finishes in this rollout
    # or obtains a free lead after the landlord and we both pass.
    i=seat
    if len(path)<=i:
        return False
    if path[i]!='过' and len(path[i].split())==remaining:
        return True
    return len(path)>i+3 and path[i+1:i+3]==['过','过']


def prefer(info,seat,sizes,choices,means,payoff,exits,successes,n):
    if not seat or sizes[2-seat]>4 or n<24:
        return None
    moves=[info.legal_actions[j] for j in choices]
    hand=tuple(info.player_hand_cards)
    rest=remove(hand,tuple(moves[0]))
    if moves[0] in bombs or rest in legal(rest,()):
        return None
    right,left=info.card_play_action_seq[-2:]
    partner_leads=(seat==1 and right and not left) or (seat==2 and left)
    eligible=[]
    for k,m in enumerate(moves):
        if m in bombs or (not m and not partner_leads):
            continue
        if m and (any(hand.count(r)==4 and m.count(r)<4 for r in m)
                  or (20 in hand and 30 in hand and (20 in m)!=(30 in m))):
            continue
        if (means[k]>=max(means)-.015 and means[k]>=means[0] and payoff[k]>=payoff[0]
                and (exits is None or exits[k]<=exits[0])
                and successes[choices[k]]-successes[choices[0]]>=.20*n):
            eligible.append(k)
    return max(eligible,key=lambda k:successes[choices[k]],default=None)


def focus(choices,totals,squared,n,moves,protected):
    # Only trim confidently inferior responses. The remaining routes keep
    # their paired samples, and pass, bombs and tactical choices survive.
    keep=[0]
    for k,j in enumerate(choices[1:],1):
        gap=(totals[0]-totals[k])/n
        error=(max(0.,squared[k]-n*gap*gap)/(n*(n-1)))**.5
        if not moves[j] or moves[j] in bombs or j in protected or gap<=.15+3.5*error:
            keep.append(k)
    if len(keep)<3:
        keep.extend(sorted((k for k in range(len(choices)) if k not in keep),
                           key=lambda k:-totals[k])[:3-len(keep)])
    return keep


def finish_feed(info,seat,pools,sizes):
    """Prove a teammate can go out next, for every compatible allocation.

    At landlord_up the landlord acts first. Reject even a possible intercept,
    including bombs, and never pass to give the landlord a free lead.
    """
    if not seat or sizes[2-seat]>3 or sum(sizes)>10:
        return None
    right,left=map(tuple,info.card_play_action_seq[-2:])
    known=tuple(info.three_landlord_cards)
    options=[tuple(m) for m in info.legal_actions
             if not m or (len(m)==sizes[2-seat] and m not in bombs)]
    if seat==2 and not left:
        options=[m for m in options if m]
    worlds=0
    for r,l,_ in allocations(pools,sizes[1],seat,known):
        worlds+=1
        partner=r if seat==1 else l
        if partner not in legal(partner,()):
            return None
        safe=[]
        for move in options:
            if seat==2 and any(legal(r,move or left)):
                continue
            # Passing twice restores the lead to the teammate.
            target=move or (left if seat==1 else ())
            if partner in legal(partner,target):
                safe.append(move)
        if not safe:
            return None
        options=safe
    return min(options,default=None) if worlds else None
