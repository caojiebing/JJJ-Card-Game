from collections import Counter, deque
from copy import copy
from concurrent.futures import ProcessPoolExecutor, BrokenExecutor, wait
from threading import Event
import os
from pathlib import Path
from functools import lru_cache, partial
from random import Random
from time import perf_counter
import sys
import numpy as np
if not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(Path(__file__).parent/'upstream'))
from douzero.env.game import GameEnv, RealCard2EnvCard, EnvCard2RealCard, AllEnvCard, bombs
from douzero.env.env import get_obs, _cards2array
from douzero.env.move_detector import get_move_type
from endgame import allocations, evaluate, legal, remove
import resnet_policy
import fpdou_policy
import control
import hand_plan
import tempo
import cooperation
import secure_finish

DATA = Path(__file__).parent/'data'
ROLES = ['landlord','landlord_down','landlord_up']


class HistoryConflict(ValueError):
    """Known past actions contradict the current observation."""
DECK = Counter(AllEnvCard)
BAR_RANKS = (17,14,13,12,11,10,9,8,7,6,5,4,3)

def cards(s):
    s = ''.join(s.upper().split()).replace('10','T').replace('大王','D').replace('小王','X')
    if set(s)-RealCard2EnvCard.keys():
        raise ValueError('10 可写 T，小王 X，大王 D')
    return sorted(RealCard2EnvCard[c] for c in s)

def show(move):
    return ' '.join(EnvCard2RealCard[c] for c in move).replace('T','10').replace('X','小王').replace('D','大王')

@lru_cache(3)
def weights(role):
    with np.load(DATA/(role+'.npz'),allow_pickle=False) as f:
        return dict(f)

def _history_state(w,history):
    h = c = np.zeros(128,np.float32)
    bias = w['lstm.bias_ih_l0'] + w['lstm.bias_hh_l0']
    for x in history @ w['lstm.weight_ih_l0'].T + bias:
        gates = x + w['lstm.weight_hh_l0'] @ h
        i,f,g,o = gates.reshape(4,128)
        c = c/(1+np.exp(-f)) + np.tanh(g)/(1+np.exp(-i))
        h = np.tanh(c)/(1+np.exp(-o))
    return h


@lru_cache(maxsize=1024)
def _worker_history(role,sequence):
    # Different hidden hands often follow the same public sequence.
    z=np.zeros((15,54),np.float32)
    if sequence:
        z[-len(sequence):]=[_encoded(m) for m in sequence]
    return _history_state(weights(role),z.reshape(5,162))


# NumPy implementation of upstream/douzero/dmc/models.py. All actions share history.
def scores(role, obs, *, small_batch=False):
    w = weights(role)
    h=(_worker_history(role,obs['sequence']) if 'sequence' in obs
       else _history_state(w,obs['z_batch'][0]))
    a = obs['x_batch']
    a = np.hstack((np.broadcast_to(h,(len(a),128)),a))
    for j in range(1,7):
        key = 'dense%d.'%j
        matrix=w[key+'weight']
        if small_batch and j<6:
            # Avoid packing a large matrix for just a few candidate rows.
            a=(matrix @ a[:,:,None])[:,:,0]
        else:
            a=a @ matrix.T
        a+=w[key+'bias']
        if j<6:
            np.maximum(a,0,out=a)
    return a.ravel()

def bid_score(hand, minimum):
    """Classic three-player bidding before the three bottom cards are revealed."""
    ranks=Counter(hand)
    if len(hand)!=17 or ranks-DECK or minimum not in (1,2,3):
        raise ValueError('请核对叫分手牌')
    rocket=ranks[20] and ranks[30]
    bombs_in_hand=sum(n==4 for n in ranks.values())
    # Count controls and reward connected ranks. A bomb counts as one unit.
    strength=2.4*ranks[30]+1.6*ranks[20]+1.25*rocket+3.5*bombs_in_hand
    strength+=sum(weight*ranks[r] for r,weight in [(17,1.25),(14,.55),(13,.2)]
                  if ranks[r]<4)
    run=pairs=0
    longest=longest_pairs=0
    for rank in range(3,15):
        run=run+1 if 0<ranks[rank]<4 else 0
        pairs=pairs+1 if 2<=ranks[rank]<4 else 0
        longest=max(longest,run)
        longest_pairs=max(longest_pairs,pairs)
    strength+=.65*(longest>=5)+.45*(longest_pairs>=3)
    strength+=.35*sum(n==3 for n in ranks.values())
    strength-=.22*max(0,sum(n==1 and r<11 for r,n in ranks.items())-3)
    score=3 if strength>=5.6 else 2 if strength>=4.3 else 1 if strength>=3.25 else 0
    # Connected low cards alone rarely buy back the lead before the bottom is known.
    if score in (1,2) and not bombs_in_hand and sum(r>=17 for r in hand)<2:
        score-=1
    return score if score>=minimum else 0


def remaining_cards(unseen, bar):
    """Only narrow the unseen pool when supplied counts agree with known plays."""
    if not bar or len(bar) not in (5,14):
        return unseen
    result=unseen.copy()
    if not 0<=bar[0]<=unseen[20]+unseen[30]:
        return unseen
    if bar[0]==0:
        result[20]=result[30]=0
    # A single unidentified joker could be either one. Keep both possibilities.
    for rank,count in zip(BAR_RANKS,bar[1:]):
        if count is None or not 0<=count<=unseen[rank]:
            return unseen
        result[rank]=count
    return result


def higher_pattern(pattern, possible):
    kind=pattern['type']
    rank=pattern['rank']
    if kind in (1,2,3,6,7):
        copies=kind if kind<=3 else 3
        # Ignoring the kicker is conservative: a higher triple might be playable.
        return any(r>rank and n>=copies for r,n in possible.items())
    if kind in (8,9,10):
        length=pattern['len']
        # Runs stop at A. Neither 2 nor a joker can extend a run.
        return any(all(possible[r]>=kind-7 for r in range(start,start+length))
                   for start in range(rank+1,16-length))
    return True


def safe_finish(hand, moves, unseen, bar):
    """Lead an unbeatable move when the remainder can go out in one turn."""
    possible=remaining_cards(unseen,bar)
    rocket=possible[20] and possible[30] and (not bar or bar[0]==2)
    largest_bomb=max((r for r,n in possible.items() if n==4),default=0)
    for move in moves:
        if not move:
            continue
        pattern=get_move_type(move)
        kind=pattern['type']
        if kind==5:
            safe=True
        elif rocket:
            continue
        elif kind==4:
            safe=move[0]>largest_bomb
        elif kind in (1,2,3,6,7,8,9,10) and not largest_bomb:
            safe=not higher_pattern(pattern,possible)
        else:
            continue
        if safe:
            rest=sorted((Counter(hand)-Counter(move)).elements())
            if rest and get_move_type(rest)['type']!=15:
                return move


def late_pools(unseen, bar, sizes, limit=8):
    """Reject missing, contradictory or incomplete rank counts."""
    if (not sizes or len(sizes)!=2 or not bar or len(bar)!=14
            or any(not isinstance(n,(int,np.integer)) for n in (*sizes,*bar)) or min(sizes)<1):
        return ()
    if sum(sizes)!=sum(bar) or sum(bar)>limit:
        return ()
    ranks=[]
    for rank,n in zip(BAR_RANKS,bar[1:]):
        if not 0<=n<=unseen[rank]:
            return ()
        ranks.extend([rank]*n)
    jokers=[j for j in (20,30) if unseen[j]]
    if not 0<=bar[0]<=len(jokers):
        return ()
    if bar[0]==1:
        return tuple(tuple(sorted(ranks+[j])) for j in jokers)
    return (tuple(sorted(ranks+(jokers if bar[0] else []))),)


@lru_cache(maxsize=512)
def finish_groups(rest):
    """Possible leads if we regain control. This is not a guaranteed win."""
    moves=legal(rest,())
    allowed=set(moves)
    if rest in allowed:
        return (rest,)
    for move in moves:
        other=remove(rest,move)
        if other and other in allowed:
            return move,other
    return ()


@lru_cache(128)
def ordered_actions(hand,target):
    # Preserve DouZero's action order (including ties) across cached scans.
    env=GameEnv(None)
    env.acting_player_position='landlord'
    env.info_sets['landlord'].player_hand_cards=list(hand)
    env.card_play_action_seq=[[],list(target)]
    return tuple(map(tuple,env.get_legal_card_play_actions()))


BLEND_MODEL='FPDou + DouZero WP'
ROLE_MODEL='地主融合 · 农民 FPDou'
PURE_MODEL='纯 FPDou WP'


def use_blend(model,seat):
    return model==BLEND_MODEL or (model==ROLE_MODEL and seat==0)


def blended_scores(info, bottom=None):
    # Both WP models predict signed outcomes. Bound the unconstrained DouZero
    # regression so outliers cannot dominate the FPDou probability.
    wp=scores(info.player_position,get_obs(info))
    return (fpdou_policy.scores(info,bottom)+np.clip(wp,-1,1))*.5


def average_observations(info,score):
    pools=getattr(info,'joker_pools',())
    if not pools:
        return score(info)
    values=[]
    for pool in pools:
        view=copy(info)
        view.other_hand_cards=list(pool)
        values.append(score(view))
    return np.mean(values,axis=0)


def suggest(hand, left, right, seat, history=(), bar=None, remaining=None, *, plan=None, trace=None, bottom=(), secure=False, blend=False, pure=False, replay=None):
    # Clockwise play: self, right, left. A visible left play takes precedence.
    if not 1<=len(hand)<=20 or Counter(hand+left+right)-DECK:
        raise ValueError('请核对张数和重复牌')
    if any(get_move_type(m)['type']==15 for m in [left,right]):
        raise ValueError('请核对桌面牌型')
    role = ROLES[seat]
    L,R = ROLES[seat-1],ROLES[(seat+1)%3]
    env = GameEnv(None)
    env.acting_player_position = role
    # Each completed round stores the visible right/left plays and our actual play.
    rounds = list(history)
    env.card_play_action_seq = [m for turn in rounds for m in turn]+[right,left]
    info = env.info_sets[role]
    info.player_hand_cards = hand
    info.legal_actions = list(map(list,ordered_actions(tuple(hand),tuple(left or right))))
    info.card_play_action_seq = env.card_play_action_seq
    info.last_move = left or right
    info.last_move_dict = {role:rounds[-1][2] if rounds else [],L:left,R:right}
    info.played_cards = {role:[],L:list(left),R:list(right)}
    for r,l,mine in rounds:
        info.played_cards[R].extend(r)
        info.played_cards[L].extend(l)
        info.played_cards[role].extend(mine)
    seen=Counter(hand+sum(info.played_cards.values(),[]))
    if seen-DECK:
        raise HistoryConflict('牌局记录不一致')
    unseen=DECK-seen
    info.num_cards_left_dict = {r:(20 if r=='landlord' else 17)-len(m)
                                for r,m in info.played_cards.items()}
    info.num_cards_left_dict[role] = len(hand)
    # A matching total cannot validate a fifth copy of a rank. Use the
    # very same physical pools for scoring, tactical proofs and search.
    pools=late_pools(unseen,bar,remaining,limit=37)
    reliable=bool(pools and all(n<=info.num_cards_left_dict[p]
                                for p,n in zip((L,R),remaining)))
    if not reliable and remaining and bar and len(bar)==14:
        if trace is not None:
            trace['counter_conflict']=True
        bar=None
    info.other_hand_cards=sorted(remaining_cards(unseen,bar).elements())
    if reliable:
        info.num_cards_left_dict[L],info.num_cards_left_dict[R]=remaining
    if min(info.num_cards_left_dict.values())<=0:
        raise HistoryConflict('请检查地主位置和剩余牌')
    info.bomb_num = sum(m in bombs for m in env.card_play_action_seq)
    if trace is not None:
        trace.update(role=role,target=show(info.last_move),legal=len(info.legal_actions),
                     reliable=reliable,sizes=info.num_cards_left_dict,
                     unseen=show(info.other_hand_cards),reason='model')
    # Only cards not yet accounted for by landlord plays are guaranteed.
    known=Counter(bottom)-Counter(info.played_cards['landlord'])
    available=Counter(info.other_hand_cards) if seat else Counter(hand)
    compatible=tuple(pool for pool in pools if not known-Counter(pool)) if seat and known else pools
    if (known-available or sum(known.values())>info.num_cards_left_dict['landlord']
            or (reliable and not compatible)):
        if trace is not None:
            trace['bottom_conflict']=True
        known.clear()
    elif reliable:
        pools=compatible
    if reliable and len(pools)==1:
        info.other_hand_cards=list(pools[0])
    if reliable and len(pools)>1:
        # One unknown joker is a mixture of two legal observations.
        info.joker_pools=pools
    if trace is not None and reliable:
        trace.update(unseen=show(info.other_hand_cards),joker_ambiguous=len(pools)>1)
    # The landlord also sees the bottom cards, but they must never be
    # subtracted from the two farmers' pool when sampling hidden hands.
    info.public_bottom=sorted(known.elements()) if reliable else []
    info.three_landlord_cards=sorted(known.elements()) if seat else []
    if trace is not None:
        trace.update(hand=show(hand),bottom=show(bottom),known=show(info.three_landlord_cards) if reliable else '',
                     bombs=info.bomb_num,positions=(role,L,R),
                     recent=[show(m) or '过' for m in info.card_play_action_seq[-15:]],
                     last=[show(info.last_move_dict[p]) or '过' for p in (role,L,R)],
                     played=[show(info.played_cards[p]) for p in (role,L,R)])
    if pure:
        # No finish shortcuts, tie heuristics, blending or search in the
        # reference path. Forced actions do not require model inference.
        moves=info.legal_actions
        if len(moves)==1:
            if trace is not None:
                trace.update(reason='forced' if moves[0] else 'no_response',
                             legal_moves=[show(moves[0]) or '不出'])
            return show(moves[0]) or '要不起'
        values=average_observations(info,lambda state:
                                    fpdou_policy.scores(state,sorted(known.elements())))
        if trace is not None:
            labels=[(show(m) or '不出',float(v)) for m,v in zip(moves,values)]
            trace.update(reason='pure',all_scores=labels,
                         scores=sorted(labels,key=lambda item:-item[1])[:5],pools=0)
        best=int(np.argmax(values))
        # Offline route comparison needs the exact raw ranking, including
        # positions where classic search would take a finish shortcut.
        if replay is not None and reliable:
            replay.append((info,seat,pools,tuple(remaining),best,values))
        return show(moves[best]) or '不出'
    if hand in info.legal_actions:
        if trace is not None:
            trace['reason']='finish'
            trace['legal_moves']=[show(m) or '不出' for m in info.legal_actions]
        return show(hand)
    if info.legal_actions==[[]]:
        if trace is not None:
            trace['reason']='no_response'
        return '要不起'
    # Left is landlord, right is our partner and acts immediately after us.
    # Only bypass scoring if every possible last card can finish before landlord.
    if seat==1 and reliable and remaining[1]==1:
        lowest=min(min(pool) for pool in pools)
        passing=(right and not left) or (len(left)==1 and left[0]<lowest)
        feed=next((m for m in info.legal_actions if len(m)==1 and m[0]<lowest),None)
        if passing or feed:
            if trace is not None:
                trace.update(reason='partner_finish',
                             legal_moves=[show(m) or '不出' for m in info.legal_actions])
            return '不出' if passing else show(feed)
    if reliable and seat and remaining[2-seat]<=3 and sum(remaining)<=10:
        feed=cooperation.finish_feed(info,seat,pools,remaining)
        if feed is not None:
            if trace is not None:
                trace.update(reason='partner_finish',
                             legal_moves=[show(m) or '不出' for m in info.legal_actions])
            return show(feed) or '不出'
    scorer=blended_scores if blend else fpdou_policy.scores
    values=average_observations(info,lambda state: scorer(state,sorted(known.elements())))
    idx = int(np.argmax(values))
    moves=info.legal_actions
    if len(info.last_move)==1 and len(moves[idx])<=1:
        leader=L if left else R
        # A near-tied pass can strand a loose single when a farmer is
        # close to going out. Keep a high control card and intact runs.
        shed=(not moves[idx] and role=='landlord' and reliable and len(hand)<=10
              and info.num_cards_left_dict[leader]<=4 and max(hand)>=17)
        if shed or (moves[idx] and (role=='landlord' or leader=='landlord')):
            # When the model is nearly tied on a single-card response, keep
            # the stronger control card and use the smallest adequate single.
            near=[j for j,move in enumerate(moves)
                  if len(move)==1 and values[idx]-values[j]<=.015]
            if shed:
                runs={c for m in legal(tuple(hand),()) if get_move_type(list(m))['type']==8 for c in m}
                near=[j for j in near if moves[j][0]<14 and hand.count(moves[j][0])==1
                      and moves[j][0] not in runs]
            elif moves[idx]:
                # Saving one rank is not worth breaking a larger group.
                near=[j for j in near if hand.count(moves[j][0])<=hand.count(moves[idx][0])]
            if near:
                cheaper=min(near,key=lambda j:moves[j][0])
                if cheaper!=idx:
                    if trace is not None:
                        trace['policy_override']=dict(from_move=show(moves[idx]) or '不出',
                                                      to_move=show(moves[cheaper]),
                                                      score_gap=float(values[idx]-values[cheaper]))
                    idx=cheaper
    # Keep a high teammate single in control on a near tie. Do not concede
    # to a short landlord, or give up a one-move remainder.
    partner_leads=(seat==2 and bool(left)) or (seat==1 and not left and bool(right))
    if (reliable and partner_leads and len(info.last_move)==1 and info.last_move[0]>=14
            and info.num_cards_left_dict['landlord']>2 and len(moves[idx])==1
            and [] in moves and values[idx]-values[moves.index([])]<=.015):
        rest=remove(tuple(hand),tuple(moves[idx]))
        if get_move_type(list(rest))['type']==15:
            if trace is not None:
                trace['policy_override']=dict(from_move=show(moves[idx]),to_move='不出',
                                              score_gap=float(values[idx]-values[moves.index([])]))
            idx=moves.index([])
    intercept=secure and reliable and secure_finish.safe_replies(info,seat,remaining)
    if intercept and idx not in intercept:
        idx=max(intercept,key=lambda j:values[j])
        if trace is not None:
            trace['forced_control']=True
    small=reliable and len(hand)+sum(remaining)<=15 and sum(remaining)<=8
    if plan is not None and reliable and len(moves)>1:
        plan.append((info,seat,pools,tuple(remaining),idx,values))
    elif small and len(moves)>1 and not intercept:
        result=evaluate(hand,moves,seat,left,right,pools,remaining[1],known=tuple(info.three_landlord_cards))
        if result:
            wins,_=result
            if max(wins)>wins[idx]:
                idx=max(range(len(moves)),key=lambda j:(wins[j],values[j]))
                if trace is not None:
                    trace['reason']='endgame'
    if trace is not None:
        top=list(map(int,np.argsort(-values,kind='stable')[:5]))
        if idx not in top:
            top.append(idx)
        trace['scores']=[(show(moves[j]) or '不出',float(values[j])) for j in top]
        trace['all_scores']=[(show(m) or '不出',float(v)) for m,v in zip(moves,values)]
        trace['pools']=len(plan[0][2]) if plan else 0
        if moves[idx]:
            groups=finish_groups(remove(tuple(hand),tuple(moves[idx])))
            if groups:
                trace['structures']={show(moves[idx]):list(map(show,groups))}
    return show(info.legal_actions[idx]) or '不出'


# name, wall-clock budget, candidate count, subsequent actions, deal cap
LEVELS=(('即时',0,0,0,0),('快速',1.3,3,5,224),('深度',2.6,4,8,320),
        ('加强',4.5,5,12,432),('精算',5.4,7,16,576))


def rollout_state(env,player,actions):
    """A synchronous observation, consumed before the next move mutates env."""
    state=env.info_sets[player]
    state.legal_actions=actions
    state.last_move=env.get_last_move()
    state.last_move_dict=env.last_move_dict
    state.bomb_num=env.bomb_num
    state.card_play_action_seq=env.card_play_action_seq
    state.three_landlord_cards=env.three_landlord_cards
    state.played_cards=env.played_cards
    state.num_cards_left_dict={p:len(env.info_sets[p].player_hand_cards) for p in ROLES}
    # Only the combined unseen ranks are observable, never their allocation.
    state.other_hand_cards=sorted(c for p in ROLES if p!=player
                                  for c in env.info_sets[p].player_hand_cards)
    return state


def closing_move(hand,moves,pools):
    """Require the same two-turn finish against every possible joker identity."""
    possible=Counter()
    for pool in pools:
        possible |= Counter(pool)
    move=safe_finish(hand,moves,possible,None)
    if move:
        rest=remove(tuple(hand),tuple(move))
        if rest in legal(rest,()):
            return move


_worker_cache=None


@lru_cache(maxsize=8192)
def _encoded(ranks):
    return _cards2array(ranks)


def _policy_obs(player,state,sequence):
    """Same feature order as DouZero, with one history shared by all actions."""
    played=state.played_cards
    last=state.last_move_dict
    fields=[state.player_hand_cards,state.other_hand_cards]
    if player=='landlord':
        first,second='landlord_up','landlord_down'
        fields.extend((state.last_move,played[first],played[second]))
        size=17
    else:
        first='landlord'
        second='landlord_up' if player=='landlord_down' else 'landlord_down'
        fields.extend((played[first],played[second],state.last_move,last[first],last[second]))
        size=20
    offset=54*len(fields)
    x=np.zeros((len(state.legal_actions),offset+size+17+15+54),np.float32)
    x[:,:offset]=np.concatenate([_encoded(bytes(m)) for m in fields])
    x[:,offset+state.num_cards_left_dict[first]-1]=1
    x[:,offset+size+state.num_cards_left_dict[second]-1]=1
    x[:,offset+size+17+state.bomb_num]=1
    x[:,-54:]=[_encoded(bytes(m)) for m in state.legal_actions]
    return dict(x_batch=x,sequence=sequence)


def _rollout_scores(player,state,leaf=False):
    # Different deals can present exactly the same observation to this
    # player. Include action order so indices always refer to the same move.
    if _worker_cache is None:
        return scores(player,get_obs(state))
    sequence=tuple(map(bytes,state.card_play_action_seq[-15:]))
    fast=not leaf and 2<=len(state.legal_actions)<=8
    key=(player,fast,bytes(state.player_hand_cards),bytes(state.other_hand_cards),
         bytes(state.last_move),state.bomb_num,
         tuple((state.num_cards_left_dict[p],bytes(state.played_cards[p]),
                bytes(state.last_move_dict[p])) for p in ROLES),
         sequence,
         tuple(map(bytes,state.legal_actions)))
    if key not in _worker_cache:
        if len(_worker_cache)>=2048:
            _worker_cache.clear()
        obs=_policy_obs(player,state,sequence)
        values=scores(player,obs,small_batch=fast)
        # A different summation order can affect near ties. Recheck those
        # with the original kernel, which also scores every rollout leaf.
        if fast and np.count_nonzero(values>=values.max()-.0001)>1:
            values=scores(player,obs)
        _worker_cache[key]=values
    return _worker_cache[key]


def rollout(info,seat,first,right,left,depth,deadline,stop,path=None,second=False,
            prefix=None,reference=None,points=False,cached=False):
    """Simulate the next decisions. Each policy sees only its own sampled hand."""
    env=GameEnv(None)
    env.acting_player_position=ROLES[seat]
    for i,hand in enumerate((info.player_hand_cards,right,left)):
        env.info_sets[ROLES[(seat+i)%3]].player_hand_cards=list(hand)
    env.played_cards={p:list(m) for p,m in info.played_cards.items()}
    env.card_play_action_seq=list(info.card_play_action_seq)
    env.last_move_dict=dict(info.last_move_dict)
    env.bomb_num=info.bomb_num
    if second:
        env.three_landlord_cards=list(resnet_policy.public_bottom(info))

    def outcome(value,extra=0):
        # The seat and all multipliers already on the table are common to
        # every choice. Only future bombs change their relative payoff.
        if not points:
            return value
        return np.array([value,value*2**(env.bomb_num-info.bomb_num+extra)])

    move=first
    for step in range(depth+1):
        if stop.is_set() or perf_counter()>=deadline:
            raise TimeoutError
        player=env.acting_player_position
        same_team=(player=='landlord')==(seat==0)
        hand=env.info_sets[player].player_hand_cards
        if step:
            actions=env.get_legal_card_play_actions()
            if hand in actions:
                if path is not None:
                    path.append(show(hand))
                return outcome(1. if same_team else -1.,int(hand in bombs))
            if len(actions)==1 and step<depth:
                move=actions[0]
            else:
                state=rollout_state(env,player,actions)
                # A hidden bomb or joker matters most if it guarantees the
                # next lead. Prove the finish using only this actor's view.
                if len(hand)<=8 and (30 in hand or 4 in Counter(hand).values()):
                    win=closing_move(hand,actions,(state.other_hand_cards,))
                    if win:
                        if path is not None:
                            path.extend([show(win),'过','过',show(remove(tuple(hand),tuple(win)))])
                        rest=list(remove(tuple(hand),tuple(win)))
                        return outcome(1. if same_team else -1.,int(win in bombs)+int(rest in bombs))
                if second and step<=3 and step<depth:
                    try:
                        best=resnet_policy.cached_reply(state) if cached else resnet_policy.propose(state)
                    except Exception as error:
                        raise PolicyUnavailable from error
                else:
                    estimates=_rollout_scores(player,state,step==depth)
                    best=int(np.argmax(estimates))
                if step==depth:
                    value=float(np.clip(estimates[best],-1,1))
                    return outcome(value if same_team else -value)
                move=state.legal_actions[best]
            if prefix is not None and step<=3:
                if not second:
                    prefix.append(move)
                elif move!=prefix[step-1]:
                    prefix=None
                elif step==3:
                    # Same three replies on the same deal. The remaining WP
                    # path is deterministic, including its terminal score.
                    return reference
        if path is not None:
            path.append(show(move) or '过')
        if len(move)==len(hand):
            return outcome(1. if same_team else -1.,int(move in bombs))
        if move:
            env.last_pid=player
        for rank in move:
            hand.remove(rank)
            if second and player=='landlord' and rank in env.three_landlord_cards:
                env.three_landlord_cards.remove(rank)
        env.played_cards[player].extend(move)
        env.last_move_dict[player]=move
        env.card_play_action_seq.append(move)
        env.bomb_num+=move in bombs
        env.get_acting_player_position()


def pass_evidence(info,seat):
    """Recent enemy-led singles/pairs passed by the other two seats."""
    if any(len(info.played_cards[p])+info.num_cards_left_dict[p]!=(20 if i==0 else 17)
           for i,p in enumerate(ROLES)):
        return ()
    seq=info.card_play_action_seq
    evidence=[]
    # The last two entries are right, left. A second pass still faces the lead.
    for i in range(len(seq)-1,max(-1,len(seq)-16),-1):
        actor=(i+1)%3
        if not actor or seq[i] or not i:
            continue
        j=i-1 if seq[i-1] else i-2
        if j<0 or len(seq[j]) not in (1,2):
            continue
        if ((seat+actor)%3==0)==((seat+j+1)%3==0):
            continue
        rank=seq[j][0]
        copies=len(seq[j])
        if rank>=(30 if copies==1 else 17):
            continue
        later=Counter(c for move in seq[i+3::3] for c in move)
        evidence.append((actor-1,rank,copies,later))
        if len(evidence)==3:
            break
    return tuple(evidence)


class HistoryEvidence(tuple):
    """Distinct enemy passes, including runs. A pass is never a hard constraint."""


class StreakEvidence(HistoryEvidence):
    """Use softer evidence for responses that would consume a control."""


def history_evidence(info,seat,*,streaks=False):
    if any(len(info.played_cards[p])+info.num_cards_left_dict[p]!=(20 if i==0 else 17)
           for i,p in enumerate(ROLES)):
        return ()
    seq=info.card_play_action_seq
    later=[Counter(),Counter()]
    seen=set()
    streak=[None,None]
    evidence=[]
    for i in reversed(range(len(seq))):
        actor=(i+1)%3
        if not actor:
            continue
        if seq[i]:
            streak[actor-1]=None
            later[actor-1].update(seq[i])
            continue
        j=i-1 if i and seq[i-1] else i-2
        if j<0 or not seq[j] or ((seat+actor)%3==0)==((seat+j+1)%3==0):
            streak[actor-1]=None
            continue
        lead=seq[j]
        kind=get_move_type(lead)['type']
        if kind not in (1,2,3,8,9,10):
            streak[actor-1]=None
            continue
        key=(actor,tuple(lead))
        repeat=streaks and streak[actor-1]==(kind,len(lead))
        streak[actor-1]=(kind,len(lead))
        if key in seen and not repeat:
            continue
        strength=.5 if key in seen else 1.3 if repeat else 1.
        seen.add(key)
        evidence.append((actor-1,min(lead),len(set(lead)),lead.count(min(lead)),
                         later[actor-1].copy(),strength*.94**((len(seq)-1-i)//3)))
    return StreakEvidence(evidence) if streaks else HistoryEvidence(evidence)


def history_weight(hands,evidence):
    penalty=0.
    counts=list(map(Counter,hands))
    for side,rank,length,copies,later,recency in evidence:
        held=counts[side]+later
        if length==1:
            # Do not assume a player would split a pair, bomb or rocket.
            replies=sum(.4 if isinstance(evidence,StreakEvidence) and r>=17 else 1.
                        for r,n in held.items() if r>rank and n==copies
                        and not (r>=20 and held[20] and held[30]))
        else:
            replies=sum(all(copies<=held[r]<4 for r in range(start,start+length))
                        for start in range(rank+1,16-length))
        penalty+=recency*min(2,replies)
    return .7**min(4.,penalty)


def deal_weight(hands,evidence):
    if isinstance(evidence,HistoryEvidence):
        return history_weight(hands,evidence)
    # Reconstruct the hand at the pass. Never assume a pass rules out a
    # response: saving a control, a pair or a bomb can be intentional.
    replies=0
    for side,rank,copies,later in evidence:
        held=Counter(hands[side])+later
        replies+=sum(r>rank and n==copies for r,n in held.items())
    return .65**min(3,replies)


def sampled_deals(pools,sizes,seat,known,limit,evidence=(),*,seed=6901):
    rng=Random(seed)
    free=[list((Counter(pool)-Counter(known)).elements()) for pool in pools]
    split=sizes[1]-(len(known) if seat==2 else 0)
    accepted=0
    while accepted<limit:
        ranks=rng.choice(free).copy()
        rng.shuffle(ranks)
        right=sorted(ranks[:split]+(list(known) if seat==2 else []))
        left=sorted(ranks[split:]+(list(known) if seat==1 else []))
        if evidence and rng.random()>deal_weight((right,left),evidence):
            continue
        accepted+=1
        yield right,left,1


def replay_plan(row):
    plan=[]
    hand,left,right=map(cards,row['cards'])
    history=[tuple(map(cards,turn)) for turn in row['history']]
    bar,sizes=row['used_counts']
    pure=row.get('profile')=='pure' or row.get('model_version')==PURE_MODEL
    suggest(hand,left,right,row['seat'],history,tuple(bar),tuple(sizes),
            plan=plan if not pure else None,pure=pure,replay=plan if pure else None,
            bottom=cards(row.get('bottom') or ''),blend=use_blend(row.get('model_version'),row['seat']))
    return plan[0] if plan else None


def compare_routes(row,stop):
    """Compare the recorded move and alternatives using only pre-turn evidence."""
    plan=replay_plan(row)
    if not plan:
        return []
    info,seat,pools,sizes,base,values=plan
    choices=[base]
    if row['actual']:
        actual=[] if row['actual']=='不出' else cards(row['actual'])
        if actual in info.legal_actions and actual!=info.legal_actions[base]:
            choices.append(info.legal_actions.index(actual))
    alternative=row.get('loss_alternative')
    if alternative:
        candidate=[] if alternative=='不出' else cards(alternative)
        if candidate in info.legal_actions and info.legal_actions.index(candidate) not in choices:
            choices.append(info.legal_actions.index(candidate))
    for j in map(int,np.argsort(-values)):
        if j not in choices and len(choices)<3:
            choices.append(j)
    right,left,_=next(sampled_deals(pools,sizes,seat,tuple(info.three_landlord_cards or ()),1,
                                   pass_evidence(info,seat)))
    paths=[]
    deadline=perf_counter()+2.
    for j in choices:
        path=[]
        move=info.legal_actions[j]
        rollout(info,seat,move,right,left,24,deadline,stop,path)
        paths.append((show(move) or '不出',path))
    return paths


def short_deals(pools,sizes,seat,known):
    # Start with pairs, then cover all other rank combinations. A partial
    # enumeration is never used to rank moves, regardless of traversal order.
    side=0 if sizes[1]<=sizes[0] else 1
    rows=list(allocations(pools,sizes[1],seat,known))
    rows.sort(key=lambda row:len(set(row[side])))
    return rows


def _warm_models():
    global _worker_cache
    _worker_cache={}
    for role in ROLES:
        weights(role)


def _cpu_times():
    if sys.platform!='win32':
        return None
    import ctypes
    idle,kernel,user=(ctypes.c_ulonglong() for _ in range(3))
    if ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
        return idle.value,kernel.value+user.value


class SearchPool(ProcessPoolExecutor):
    """Adjust outstanding jobs without restarting warmed processes mid-turn."""
    def __init__(self,count):
        super().__init__(count,initializer=_warm_models)
        self.capacity=count
        self.window=count+count//2
        self.sample=_cpu_times()
        self.checked=perf_counter()

    def queue_limit(self):
        now=perf_counter()
        if now-self.checked>=.5:
            previous=self.sample
            self.checked=now
            self.sample=_cpu_times()
            if previous and self.sample and self.sample[1]>previous[1]:
                idle=(self.sample[0]-previous[0])/(self.sample[1]-previous[1])
                if idle<.08:
                    self.window=max(max(1,self.capacity//2),min(self.window,self.capacity)-1)
                elif idle>.2:
                    self.window=min(self.capacity*3//2,self.window+2)
        return self.window


def start_workers():
    # Reserve logical processors for the scanner, game and display.
    count=min(12,(os.cpu_count() or 1)*2//3)
    if count<2:
        return None
    pool=None
    try:
        pool=SearchPool(count)
        for _ in range(count):
            pool.submit(os.getpid)
        return pool
    except (OSError,RuntimeError):
        if pool:
            pool.shutdown(wait=False,cancel_futures=True)
        return None


class PolicyUnavailable(Exception):
    pass


def _trial(info,seat,choices,row,depth,deadline,record,dual=False,points=False,stop=None,optimized=False,*,check_only=False):
    right,left,_=row
    stop=stop or Event()
    if check_only:
        results=[rollout(info,seat,info.legal_actions[j],right,left,depth,deadline,stop,
                         second=True,cached=True) for j in choices]
        return results,None,False
    paths=[[] for _ in choices] if record else None
    prefixes=[[] for _ in choices] if dual else None
    outcomes=[rollout(info,seat,info.legal_actions[j],right,left,depth,deadline,stop,
                      paths[k] if paths else None,False,prefixes[k] if dual else None,None,points)
              for k,j in enumerate(choices)]
    failed=False
    if dual:
        # Only combine complete paired runs. Both use the same WP leaf scale.
        try:
            extra=[rollout(info,seat,info.legal_actions[j],right,left,depth,deadline,stop,
                           second=True,prefix=prefixes[k],reference=outcomes[k],points=points,cached=optimized)
                   for k,j in enumerate(choices)]
        except PolicyUnavailable:
            failed=True
        else:
            outcomes=[(a+b)/2 for a,b in zip(outcomes,extra)]
    if record=='short':
        paths=[path[:7] for path in paths]
    return outcomes,paths,failed


def _ordered_trials(rows,info,seat,choices,depth,deadline,stop,record,pool,boundaries,dual=False,trace=None,interval=4,points=False,optimized=False,*,check_only=False):
    # Never schedule across a pruning/extension decision. Consume in deal
    # order, even when a later (easier) deal has already finished.
    pending=deque()
    completed={}
    active={}
    run=partial(_trial,check_only=True) if check_only else _trial
    rows=iter(rows)
    sent=0
    try:
        for end in boundaries:
            while pending or sent<end:
                if stop.is_set() or perf_counter()>=deadline:
                    return
                window=pool.queue_limit() if isinstance(pool,SearchPool) else (16 if pool else 1)
                while sent<end and len(pending)<window:
                    row=next(rows)
                    args=(info,seat,tuple(choices),row,depth,deadline,record if sent==0 else ('short' if record=='all' else False),
                          bool(dual and sent%interval==0),points)
                    # The observation and deadline are fixed within one search.
                    # Preserve sampling weight even when two allocations coincide.
                    key=(args[2],tuple(row[0]),tuple(row[1]),args[-2]) if optimized else None
                    future=active.get(key)
                    if pool and future is None and key not in completed:
                        try:
                            future=pool.submit(run,*args,optimized=optimized)
                            if optimized:
                                active[key]=future
                        except (BrokenExecutor,OSError,RuntimeError):
                            pool=None
                    pending.append((args,future,key))
                    sent+=1
                args,future,key=pending[0]
                try:
                    if key in completed:
                        outcomes,paths,failed=completed[key]
                        if trace is not None:
                            trace['reused_trials']=trace.get('reused_trials',0)+1
                    elif future:
                        while not future.done():
                            if stop.is_set() or perf_counter()>=deadline:
                                return
                            wait((future,),timeout=.01)
                        outcomes,paths,failed=future.result()
                    else:
                        outcomes,paths,failed=run(*args,stop,optimized)
                except TimeoutError:
                    return
                except (BrokenExecutor,OSError):
                    pool=None
                    outcomes,paths,failed=run(*args,stop,optimized)
                if optimized:
                    active.pop(key,None)
                    if not failed and len(completed)<1024:
                        completed[key]=(outcomes,paths,failed)
                if failed:
                    dual=False
                    if trace is not None:
                        trace['resnet_error']='PolicyUnavailable'
                elif args[-2] and trace is not None:
                    trace['dual_trials']=trace.get('dual_trials',0)+1
                pending.popleft()
                yield args[3],np.asarray(outcomes),paths
    except TimeoutError:
        return
    finally:
        for _,future,_ in pending:
            if future:
                future.cancel()


def tactical_choices(moves,seat,sizes,base,values):
    """Short seats merit a paired trial, never an unconditional override."""
    left,right=sizes
    by_size={n:[j for j,m in enumerate(moves) if len(m)==n and m[0]==m[-1]]
             for n in (1,2)}
    # Also test feeding a partner across the landlord. Simulate the interception.
    if seat:
        partner=sizes[2-seat]
        if partner<=2 and by_size[partner]:
            yield min(by_size[partner],key=lambda j:moves[j][0])
    threats=set(sizes if not seat else (sizes[seat-1],))
    if threats.intersection((1,2)):
        if len(moves[base]) in threats and [] not in moves:
            safe=[j for j,m in enumerate(moves) if len(m) not in threats]
            if safe:
                yield max(safe,key=lambda j:values[j])
        for n in (1,2):
            if n in threats and by_size[n] and (len(moves[base])==n or not moves[base]):
                yield max(by_size[n],key=lambda j:moves[j][0])


def team_candidates(moves,seat,sizes,base,values,finish):
    # Test a cheap three-card or four-card lead for a short teammate.
    # Neither the actual partner hand nor a guessed rank is used here.
    if seat and [] not in moves and sizes[2-seat] in (3,4):
        n=sizes[2-seat]
        feeds=[i for i,m in enumerate(moves) if len(m)==n and m not in bombs]
        if feeds:
            yield min(feeds,key=lambda i:(get_move_type(moves[i])['rank'],-values[i]))
    # Include both sides of the bomb decision even if the policy top-k
    # contains only ordinary plays or only bombs.
    explosive=moves[base] in bombs
    alternatives=[i for i,m in enumerate(moves) if (m in bombs)!=explosive]
    if alternatives and (finish or explosive):
        yield max(alternatives,key=lambda i:values[i])


def points_choice(info,seat,sizes,choices,means,payoff,squared,n,finish):
    """Break close WP decisions using paired net units and teammate control."""
    if n<24:
        return None
    moves=[info.legal_actions[i] for i in choices]
    # Right farmer led, landlord passed. Passing returns control immediately
    # to our short partner. Never interrupt a one-move finish to do so.
    right,left=info.card_play_action_seq[-2:]
    partner_leads=(seat==1 and right and not left) or (seat==2 and left)
    if (seat==1 and right and not left and sizes[1]<=3 and sizes[0]>2
            and [] in moves and moves[0]):
        k=moves.index([])
        rest=list(remove(tuple(info.player_hand_cards),tuple(moves[0])))
        if (rest and get_move_type(rest)['type']==15 and means[k]>=max(means)-.015
                and payoff[k]>=payoff[0]):
            return k,'partner_control'
    if not any(m in bombs for m in moves):
        return None
    for k in np.argsort(-payoff,kind='stable'):
        if k==0:
            break
        if means[k]<max(means)-.03 or (moves[k] in bombs)==(moves[0] in bombs):
            continue
        # An optimistic WP leaf is insufficient to spend a bomb for profit.
        # A tactical rescue with a clear win-rate gain is handled separately.
        if moves[k] in bombs and (not finish or means[k]<.30 or partner_leads):
            continue
        delta=payoff[k]-payoff[0]
        variance=max(0.,(squared[k]-delta**2/n)/(n-1))
        if delta/n>.08+2.6*(variance/n)**.5:
            return int(k),'bomb_value'
    return None


def control_changes(moves,choices,base,challenger,sizes,partner_leads):
    """A short rollout can overvalue taking the lead with the last control card."""
    if challenger!=base or min(sizes)<=4 or moves[base] in bombs:
        return set()
    # Be careful about bombing a teammate, but leave attacks on the landlord
    # alone. A single joker also deserves scrutiny when a cheaper single works.
    cheaper=len(moves[base])==1 and moves[base][0]<20
    return {j for j in choices if j!=base and
            ((partner_leads and not moves[base] and moves[j] in bombs)
             or (cheaper and moves[j] in ([20],[30])))}


def confirm_change(info,seat,choices,rows,count,depth,deadline,stop,pool):
    """Change the first three replies to ResNet, then play to the finish with WP."""
    n=net=0
    try:
        for _,scores,_ in _ordered_trials(rows,info,seat,choices,depth,deadline,stop,False,
                                           pool,[count],optimized=True,check_only=True):
            n+=1
            net+=int(scores[1]>scores[0])-int(scores[0]>scores[1])
    except PolicyUnavailable:
        return 0,0
    return n,net


def finish_only(plan,stop,*,seconds=.08):
    """Compare the immediate desktop answer with proven finishes only."""
    info,seat,pools,sizes,base,values=plan
    moves=info.legal_actions
    original=show(moves[base]) or '不出'
    if seconds<=0 or stop.is_set():
        return original
    deadline=perf_counter()+seconds
    if len(info.player_hand_cards)<=10:
        win=closing_move(info.player_hand_cards,[moves[base]]+moves,pools)
        if win and not stop.is_set() and perf_counter()<deadline:
            return show(win)
    proof=secure_finish.prove(plan,deadline,stop)
    if proof and not stop.is_set() and perf_counter()<deadline:
        return show(moves[proof[0]]) or '不出'
    return original


def deepen(plan,level,stop,trace=None,seconds=None,pool=None,profile='classic',sample_cap=None):
    """Only score complete paired trials, using identical deals across choices."""
    requested=profile
    verified=profile=='verified'
    if verified:
        profile='classic'
    precise=profile=='classic' and level==4
    live_policy=profile in ('classic','legacy1014') and level>=2
    if profile in ('legacy1013','legacy1014'):
        profile='classic'
    forced_control=False
    if profile in ('classic','secure'):
        restricted=secure_finish.take_control(plan)
        forced_control=restricted is not plan
        if trace is not None and forced_control:
            trace['forced_control']=True
        plan=restricted
    info,seat,pools,sizes,base,values=plan
    _,budget,width,depth,limit=LEVELS[level]
    if profile not in ('classic','dual','history','combined','points','control','planning','streaks','tempo','team','secure'):
        raise ValueError(profile)
    optimized=profile=='secure' and level>=2
    cooperative=profile in ('team','secure') and level>=2
    strategic=profile in ('tempo','team','secure') and level>=2
    planning=profile in ('planning','streaks','tempo','team','secure') and level>=2
    enhanced=profile in ('control','planning','streaks','tempo','team','secure') and level>=2
    enemy=min(sizes) if not seat else sizes[seat-1]
    threatened=(enhanced and enemy<=4) or (live_policy and enemy<=5)
    short_partner=live_policy and seat and sizes[2-seat]<=4
    points=profile in ('points','control','planning','streaks','tempo','team','secure') and level>=2
    dual=profile in ('dual','combined','points','control','planning','streaks','tempo','team','secure') and level>=2
    if sample_cap is not None:
        limit=min(limit,sample_cap)
    if seconds is not None:
        budget=min(budget,max(0.,seconds))
    known=tuple(info.three_landlord_cards or ())
    if trace is not None:
        trace.update(budget=budget,known=show(known),profile=requested)
    moves=info.legal_actions
    original=show(moves[base]) or '不出'
    if trace is not None:
        trace.update(base=original,level=level)
    if not budget or stop.is_set():
        return original,'即时'
    if forced_control and len(moves)==1:
        if trace is not None:
            trace['reason']='forced_control'
        return original,'拦截报单'
    started=perf_counter()
    deadline=started+budget
    small=sum(sizes)<=8 and len(info.player_hand_cards)+sum(sizes)<=15
    if not small and level>=2 and len(info.player_hand_cards)<=10:
        forced=closing_move(info.player_hand_cards,[moves[base]]+moves,pools)
        if forced:
            if trace is not None:
                trace.update(reason='forced_finish',closing=show(forced))
            return show(forced),'可控两手收尾'
    if optimized or (profile=='classic' and level>=2 and sum(sizes)<=11):
        proof=secure_finish.prove(plan,min(deadline,started+min(.16,budget*.10)),stop)
        if proof and not stop.is_set() and perf_counter()<deadline:
            j,worlds=proof
            answer=show(moves[j]) or '不出'
            if trace is not None:
                trace.update(reason='forced_finish',proof_worlds=worlds,closing=answer)
            return answer,'全分牌可胜'
    # Reserve most of the clock for policy rollouts if the larger tree times out.
    extended=(level>=2 and 9<=sum(sizes)<=10
              and len(info.player_hand_cards)+sum(sizes)<=15)
    if enhanced and min(sizes)<=4 and sum(sizes)<=11 and len(moves)<=12:
        extended=extended or len(info.player_hand_cards)+sum(sizes)<=16
    if small or extended:
        remaining=max(0.,deadline-perf_counter())
        allowance=remaining if small else min(.85,remaining*.25)
        result=evaluate(info.player_hand_cards,moves,seat,info.card_play_action_seq[-1],
                        info.card_play_action_seq[-2],pools,sizes[1],allowance,stop,known)
        if result and not stop.is_set():
            wins,_=result
            if trace is not None:
                trace.update(reason='endgame',total=result[1],
                             wins=[(show(m) or '不出',w) for m,w in zip(moves,wins)])
            j=base if wins[base]==max(wins) else max(range(len(moves)),key=lambda k:(wins[k],values[k]))
            return show(moves[j]) or '不出','残局已算完'
        if small or stop.is_set() or perf_counter()>=deadline:
            if trace is not None:
                trace['reason']='endgame_incomplete'
            return original,'沿用快答'
    # The candidate scan has its own 40 ms cap within the original deadline.
    scan_start=perf_counter()
    if not width:
        return original,'即时'
    choices=[base]
    if [] in moves and moves.index([])!=base:
        choices.append(moves.index([]))
    for j in np.argsort(-values):
        if len(choices)>=width:
            break
        if j not in choices:
            choices.append(int(j))
    # Include up to two overlooked finishes. They face the same sampled
    # deals and the same evidence threshold as every other challenger.
    short_hand=level>=2 and len(info.player_hand_cards)<=8
    finishes=set()
    if level>=2:
        extra=0
        hand=tuple(info.player_hand_cards)
        for j in map(int,np.argsort(-values,kind='stable')[:32]):
            if stop.is_set() or perf_counter()>=min(deadline,scan_start+.04):
                break
            if not moves[j]:
                continue
            groups=finish_groups(remove(hand,tuple(moves[j])))
            if not groups:
                continue
            if j not in choices:
                if extra>=2:
                    continue
                choices.append(j)
                extra+=1
            if j!=base:
                finishes.add(j)
            if trace is not None:
                trace.setdefault('structures',{})[show(moves[j])]=list(map(show,groups))
    # Compare cashing a run now with shedding a spare single first.
    preserve=None
    if (level>=3 and not info.last_move and len(info.player_hand_cards)<=9
            and get_move_type(moves[base])['type'] in (8,9,10)):
        spare=remove(tuple(info.player_hand_cards),tuple(moves[base]))
        preserve=next((int(j) for j in np.argsort(-values)
                       if len(moves[j])==1 and moves[j][0] in spare),None)
        if preserve is not None and preserve not in choices:
            choices.append(preserve)
    if level>=2 and min(sizes)<=2:
        for j in tactical_choices(moves,seat,sizes,base,values):
            if j not in choices:
                choices.append(j)
                if trace is not None:
                    trace['tactical']=show(moves[j])
                if not precise:
                    break
    if threatened and not short_hand:
        for j in control.guards(moves,values,sizes,seat):
            if j not in choices:
                choices.append(j)
    if short_hand:
        # Compare every legal first move, including pass, on the same deals.
        choices=[base]+[j for j in range(len(moves)) if j!=base]
    elif level>=2 and not info.last_move:
        # Before splitting a pair or a run, also test playing it intact.
        single=moves[base][0] if len(moves[base])==1 else None
        kinds={get_move_type(moves[j])['type'] for j in choices}
        for j in map(int,np.argsort(-values,kind='stable')):
            kind=get_move_type(moves[j])['type']
            intact=kind==2 and moves[j][0]==single
            if j not in choices and (intact or (kind in (2,8,9) and kind not in kinds)):
                choices.append(j)
                kinds.add(kind)
    costs={}
    partner_leads=(seat==2 and info.card_play_action_seq[-1]) or (
        seat==1 and not info.card_play_action_seq[-1] and info.card_play_action_seq[-2])
    if planning and min(sizes)>4 and not partner_leads and moves[base]:
        try:
            costs=hand_plan.plans(info.player_hand_cards,moves,min(deadline,scan_start+.04),stop)
        except TimeoutError:
            if trace is not None:
                trace['planning_timeout']=True
        else:
            alternative=hand_plan.nominate(moves,base,values,costs)
            if alternative is not None and alternative not in choices:
                choices.append(alternative)
            if trace is not None:
                trace['remaining_turns']={show(moves[j]):costs[j][0] for j in choices if j in costs}
    # For small unknown pools, merge equal-rank deals and retain their
    # physical multiplicities. Simulate every candidate until someone wins.
    terminal=False
    if level==4 and sum(sizes)<=11 and len(moves)<=10 and len(pools)==1:
        splits=short_deals(pools,sizes,seat,known)
        if len(splits)*len(moves)<=320:
            terminal=True
            choices=[base]+[i for i in range(len(moves)) if i!=base]
            depth=3*(len(info.player_hand_cards)+sum(sizes))
    full=terminal or min(sizes)<=2
    # Compare the two policies on identical deals. Their raw scores have
    # different scales, so only compare outcomes on a shared scale.
    challenger=None
    if not terminal and not stop.is_set() and perf_counter()<deadline:
        try:
            if getattr(info,'joker_pools',()):
                seq=info.card_play_action_seq
                start=next((i for i,m in enumerate(seq) if m),len(seq))
                predictions=average_observations(info,lambda state: resnet_policy.predict(state,seq[start:]))
                nominations=np.argsort(-predictions,kind='stable')[:3 if dual else 1].tolist()
            else:
                nominations=resnet_policy.ranked(info) if dual else [resnet_policy.propose(info)]
            challenger=nominations[0]
            if dual and challenger==base:
                nominations=nominations[:1]
        except Exception as error:
            # Missing runtime, corrupt weights or a failed native inference.
            if trace is not None:
                trace['resnet_error']=type(error).__name__
        else:
            if trace is not None:
                trace.update(resnet_move=show(moves[challenger]) or '不出',
                             resnet_added=challenger not in choices)
            for index in nominations:
                if index not in choices:
                    choices.append(index)
    points=points and not full
    # A fixed horizon can prefer spending a bomb to regain the lead even
    # when the same deals lose more often after play continues.
    finish_sample=(short_hand or level==4) and not full
    risky=set()
    if profile=='classic' and full and not terminal and (level in (1,2) or precise):
        # Cover every split as before, but score actual wins when either
        # neighbour can finish in one or two turns. Partial results are ignored.
        splits=short_deals(pools,sizes,seat,known)
        terminal=True
        depth=3*(len(info.player_hand_cards)+sum(sizes))
    if profile=='classic' and not full:
        # Long hands have the most opportunities for a misleading leaf score.
        # Keep the wider scan for bombs, short opponents and potential finishes.
        ordinary=(challenger is not None and not finishes and not threatened and len(info.player_hand_cards)>9 and min(sizes)>4
                  and not control_changes(moves,choices,base,challenger,sizes,partner_leads)
                  and not any(m in bombs for m in moves)
                  and not any(len(m)>=len(info.player_hand_cards)-2 for m in moves))
        if ordinary:
            if challenger==base:
                if trace is not None:
                    trace.update(reason='agreement',trials=0,candidates=[original])
                return original,'双模型一致'
            if not finish_sample:
                choices=[base,challenger]
                finish_sample=True
        elif not finish_sample:
            # A short rollout may nominate a move, never promote it by itself.
            risky=set(choices[1:])
    if points or short_partner:
        for j in team_candidates(moves,seat,sizes,base,values,finish_sample):
            if j not in choices:
                choices.append(j)
    # A short horizon can reward winning the trick with a joker even when
    # it is the last way back in. Compare complete games in close response sets.
    if (cooperative and not full and not finish_sample and len(info.last_move)==1
            and len(choices)<=4 and values[base]<0 and moves[base]!=[30]
            and any(moves[j]==[30] for j in choices)):
        finish_sample=True
        if trace is not None:
            trace['joker_check']=True
    if threatened and full and not terminal:
        splits=short_deals(pools,sizes,seat,known)
        if len(splits)*len(choices)<=96 and len(info.player_hand_cards)+sum(sizes)<=22:
            terminal=True
            depth=3*(len(info.player_hand_cards)+sum(sizes))
    if finish_sample:
        # At most two passes between plays. Score only actual simulated wins.
        depth=3*(len(info.player_hand_cards)+sum(sizes))
    # Only reserve time once the first pass can actually qualify for a check.
    # Slow machines and full enumerations keep the entire original deadline.
    check=precise and finish_sample and challenger is not None and limit>=64
    if verified and not full:
        # A horizon scan may nominate a challenger. Keep time for replies
        # from an independent policy, even at normal desktop depth.
        check=True
    if check:
        check_min=96 if trace and trace.get('clock_missing') else 64
        if verified:
            check_min=24
        check_start=deadline-min(.55,budget*.17)
        if trace is not None:
            trace['check_budget']=round(deadline-check_start,3)
    if trace is not None:
        trace.update(candidates=[show(moves[j]) or '不出' for j in choices],depth=depth,
                     finish_sample=finish_sample)
    if full:
        rows=splits if terminal else short_deals(pools,sizes,seat,known)
        possible=sum(weight for _,_,weight in rows)
    else:
        infer=history_evidence if profile in ('history','combined','points','control','planning','streaks','tempo','team','secure') else pass_evidence
        if (profile=='streaks' and level>=2) or (live_policy and min(sizes)<=5):
            evidence=history_evidence(info,seat,streaks=True)
        else:
            evidence=infer(info,seat) if level>=2 else ()
        if trace is not None:
            trace['pass_count']=len(evidence)
        rows=sampled_deals(pools,sizes,seat,known,2*limit if level>=3 else limit,evidence)
    if cooperative:
        styles=cooperation.tendencies(info,seat,ROLES)
        if trace is not None:
            trace['opponents']=styles
        handoffs=Counter()
    if strategic:
        routes={j:tempo.Routes() for j in choices}
        simple=(not full and not finish_sample and min(sizes)>5 and len(choices)<=4
                and all(moves[j] not in bombs for j in choices))
        if trace is not None:
            trace['adaptive']='simple' if simple else 'deep'
    totals=np.zeros(len(choices))
    squared=np.zeros(len(choices))
    if threatened:
        exits=np.zeros(len(choices))
    if points:
        payoff=np.zeros(len(choices))
        payoff_squared=np.zeros(len(choices))
    trials=covered=pairs=0
    labels=[show(moves[j]) or '不出' for j in choices]
    checkpoint=.25
    risks=Counter()
    boundaries=[len(rows)] if full else [limit]
    prune=(not full and not short_hand and level>=3 and len(choices)>3
           and (len(info.player_hand_cards)<=9 or (profile=='classic' and level==4)) and limit>12)
    trim=cooperative and not full and not short_hand and len(choices)>4 and not prune and limit>12
    if trim:
        boundaries.insert(0,12)
    if not full and level>=3:
        if prune:
            boundaries.insert(0,12)
        boundaries.append(2*limit)
    for (right,left,weight),outcomes,paths in _ordered_trials(
            rows,info,seat,choices,depth,deadline,stop,'all' if strategic else trace is not None,pool,boundaries,
            dual and not full and challenger is not None,trace,8 if challenger==base else 4,points,
            optimized or (profile=='classic' and not full)):
        trials+=1
        covered+=weight
        if strategic and paths:
            for j,path in zip(choices,paths):
                routes[j].add(path,weight)
                if cooperative and seat and sizes[2-seat]<=4:
                    handoffs[j]+=weight*cooperation.handoff(path,seat,sizes[2-seat])
        if trace is not None:
            opponents=(right,left) if seat==0 else (left,) if seat==1 else (right,)
            for opponent in opponents:
                if 30 in opponent:
                    risks['big_joker']+=weight
                if 20 in opponent and 30 in opponent:
                    risks['rocket']+=weight
            if any(4 in Counter(h).values() for h in opponents):
                risks['bomb']+=weight
            if any(len(h)==2 and h[0]==h[1] for h in opponents):
                risks['last_pair']+=weight
        if any(len(h)==2 and h[0]==h[1] for h in (left,right)):
            pairs+=weight
        if points:
            outcomes,units=outcomes.T
            payoff+=units
            payoff_squared+=(units-units[0])**2
        if threatened:
            for k,j in enumerate(choices):
                if control.exposed(seat,info.card_play_action_seq,moves[j],right,left):
                    exits[k]+=weight
        totals+=weight*outcomes
        squared+=(outcomes-outcomes[0])**2
        # Keep the baseline and two challengers on identical deals. Never
        # prune exhaustive searches or compare candidates with unequal counts.
        if (prune or trim) and trials==12:
            ranking=sorted(range(1,len(choices)),key=lambda k:totals[k]+4*values[choices[k]],reverse=True)
            keep=[0,*ranking[:2]]
            if preserve is not None and choices.index(preserve) not in keep:
                keep[-1]=choices.index(preserve)
            if challenger is not None and choices.index(challenger) not in keep:
                keep.append(choices.index(challenger))
            if profile=='classic':
                keep.extend(k for k,j in enumerate(choices) if j in finishes and k not in keep)
                if threatened:
                    safest=int(np.argmin(exits))
                    if safest not in keep:
                        keep.append(safest)
                if short_partner:
                    feeds=set(team_candidates(moves,seat,sizes,base,values,False))
                    keep.extend(k for k,j in enumerate(choices) if k not in keep and
                                (j in feeds or (partner_leads and not moves[j])))
                if precise and seat and partner_leads and [] in moves:
                    # Let a teammate retain the lead even if the first 12
                    # deals favour overtaking. The final decision stays paired.
                    passing=choices.index(moves.index([]))
                    if passing not in keep:
                        keep.append(passing)
            if trim:
                protected={preserve,challenger}
                if any(row['style']=='留炸' for row in styles.values()):
                    # Keep a high single/pair available for a later interception.
                    for size in (1,2):
                        replies=[j for j in choices if len(moves[j])==size]
                        if replies:
                            protected.add(max(replies,key=lambda j:moves[j][0]))
                if seat and sizes[2-seat]<=4:
                    protected.update(j for j in choices if len(moves[j])==sizes[2-seat])
                if threatened:
                    protected.add(choices[int(np.argmin(exits))])
                keep=cooperation.focus(choices,totals,squared,trials,moves,protected)
            if trace is not None:
                trace['focus']=[labels[k] for k in keep]
            choices[:]=[choices[k] for k in keep]
            labels=[labels[k] for k in keep]
            totals,squared=totals[keep],squared[keep]
            if threatened:
                exits=exits[keep]
            if points:
                payoff,payoff_squared=payoff[keep],payoff_squared[keep]
        if trace is not None:
            if paths and trials==1:
                trace['routes']=list(zip(labels,paths))
            elapsed=perf_counter()-started
            # Keep every completed group for cancellation. Only publish at
            # checkpoints. Pair-first enumeration is biased until complete.
            sample=[]
            if not full:
                interim=totals/covered if finish_sample else (totals+4*values[choices])/(covered+4)
                sample=list(zip(labels,map(float,interim)))
            trace['latest']=dict(trials=trials,means=sample,elapsed_ms=round(1000*elapsed),
                                 covered=covered,possible=possible if full else None)
            if trials==1 or elapsed>=checkpoint:
                trace['partial']=trace['latest']
                if elapsed>=checkpoint:
                    checkpoint=.5 if elapsed<.5 else 1. if elapsed<1 else int(elapsed)+1.
        if check and trials>=check_min and perf_counter()>=check_start:
            break
        # Only pay for complete games when the short scan proposes a change.
        if risky and trials in (24,48,96,192):
            interim=(totals+4*values[choices])/(covered+4)
            leader=int(np.argmax(interim))
            if choices[leader] in risky and interim[leader]-interim[0]>.05:
                break
        # Standard live games can stop when every alternative clearly trails.
        clear_base=(profile=='classic' and not full and trials in ((48,96,192) if live_policy else (96,)) and min(sizes)>5
                    and trace is not None and trace.get('clock_seconds') is not None
                    and all(moves[j] not in bombs for j in choices))
        if ((strategic and simple) or clear_base) and tempo.settled(totals,squared,trials):
            if trace is not None:
                trace['early_decision']=True
            break
        # Live players often act before the entire budget expires. Only
        # stop early on a clear paired advantage at fixed checkpoints.
        if (not full and level>=3 and trials in (48,96,192,384,576,768,960) and trace is not None
                and (trace.get('clock_seconds') is not None or (check and trace.get('clock_missing')))
                and not stop.is_set()):
            estimates=totals/covered if finish_sample else (totals+4*values[choices])/(covered+4)
            leader=int(np.argmax(estimates))
            delta=totals[leader]-totals[0]
            variance=max(0.,(squared[leader]-delta*delta/trials)/(trials-1))
            error=(variance/trials)**.5
            if check and trials>=192 and not threatened and not short_partner:
                cutoff=max(.06,3.2*error)
            else:
                cutoff=max(.02,3*error) if finish_sample and trials>=384 else .08+3.5*error
            if (estimates[leader]-estimates[0]>cutoff
                    and np.count_nonzero(estimates==estimates[leader])==1):
                trace['early_decision']=True
                break
        if not full and trials==limit and level>=3:
            # Spend spare time only on a meaningful challenge to the model.
            scores_now=totals/covered if finish_sample else (totals+4*values[choices])/(covered+4)
            if max(scores_now)-scores_now[0]<=(.02 if finish_sample and trials>=384 else .05):
                break
            if trace is not None:
                trace['extended']=True
    if trace is not None:
        trace.update(trials=trials,depth=depth,mode='enumerate' if full else 'sample')
        if covered and (not full or covered==possible):
            trace['risks']={k:round(v/covered,4) for k,v in risks.items()}
        if full:
            trace.update(covered=covered,possible=possible,pairs=pairs)
    if stop.is_set() or not covered or (full and covered!=possible):
        if trace is not None:
            trace['reason']='incomplete'
        return original,'未算完 · 用初评'
    if risky and trials>=24:
        interim=(totals+4*values[choices])/(covered+4)
        leader=int(np.argmax(interim))
        if choices[leader] in risky and interim[leader]-interim[0]>.05:
            # Replay both actions to the end on the same distribution. Never
            # mix horizon estimates with terminal outcomes or extend the clock.
            choices=[base,choices[leader]]
            labels=[labels[0],labels[leader]]
            finish_sample=True
            depth=3*(len(info.player_hand_cards)+sum(sizes))
            rows=sampled_deals(pools,sizes,seat,known,limit,evidence,seed=6902)
            if trace is not None:
                trace.update(control_check=True,screen_trials=trials,focus=labels,
                             finish_sample=True,depth=depth)
            trials=covered=0
            # This second pass contains only two candidates on fresh deals.
            if threatened:
                exits=np.zeros(2)
            totals=np.zeros(2)
            squared=np.zeros(2)
            replay_deadline=check_start if verified else deadline
            for (right,left,_),outcomes,_ in _ordered_trials(rows,info,seat,choices,depth,replay_deadline,stop,
                                                 False,pool,[limit],optimized=True):
                trials+=1
                if threatened:
                    for k,j in enumerate(choices):
                        exits[k]+=control.exposed(seat,info.card_play_action_seq,moves[j],right,left)
                totals+=outcomes
                squared+=(outcomes-outcomes[0])**2
            covered=trials
            if trace is not None:
                trace['trials']=trials
            if stop.is_set() or not trials:
                if trace is not None:
                    trace['reason']='incomplete'
                return original,'未算完 · 用初评'
    # Compare each candidate with the original on the SAME deals. The
    # standard error applies only to sampling, not exhaustive allocation.
    if finish_sample:
        means=totals/covered
    elif terminal:
        # Outcomes are ±1 for every physical split, not predicted probabilities.
        means=totals/covered
        if trace is not None:
            trace.update(terminal=True,total=covered,wins=list(zip(labels,((totals+covered)/2).astype(int).tolist())))
    else:
        means=(totals+4*values[choices])/(covered+4)
    best=int(np.argmax(means))
    gain=float(means[best]-means[0])
    margin=0.
    if not full and trials>1:
        delta=totals[best]-totals[0]
        variance=max(0.,(squared[best]-delta*delta/trials)/(trials-1))
        margin=2.6*(variance/trials)**.5
    # For a sufficiently large sample of final outcomes require both a
    # meaningful advantage and statistical separation, without adding them.
    # Terminal scores are +/-1 for our side. A .02 gap is one win percentage point.
    minimum=.02 if finish_sample and trials>=384 else .05
    threshold=max(minimum,margin) if finish_sample and trials>=64 else minimum+margin
    if not full and trials<24:
        reason='few_samples'
    elif gain<=minimum:
        reason='small_gain'
    elif gain<=threshold:
        reason='uncertain'
    else:
        reason='improved'
    if points and trials>=24 and reason!='improved':
        selected=points_choice(info,seat,sizes,choices,means,payoff,payoff_squared,trials,finish_sample)
        if trace is not None:
            trace['net_units']=list(zip(labels,(payoff/trials).tolist()))
        if selected:
            best,criterion=selected
            reason='improved'
            if trace is not None:
                trace.update(criterion=criterion,selected=labels[best],
                             net_gain=float((payoff[best]-payoff[0])/trials))
    if cooperative and seat and points and sizes[2-seat]<=4 and trials>=24:
        if trace is not None:
            trace['handoffs']={label:handoffs[j] for j,label in zip(choices,labels)}
        if reason!='improved':
            k=cooperation.prefer(info,seat,sizes,choices,means,payoff,
                                 exits if threatened else None,handoffs,trials)
            if k is not None:
                best=k
                reason='improved'
                gain=float(means[k]-means[0])
                if trace is not None:
                    trace.update(criterion='partner_handoff',selected=labels[k])
    if strategic and costs and points and trials>=24 and reason!='improved':
        k=tempo.prefer(routes,choices,moves,means,payoff,costs)
        if k is not None:
            best=k
            reason='improved'
            gain=float(means[k]-means[0])
            if trace is not None:
                trace.update(criterion='initiative',selected=labels[k])
    if costs and points and trials>=24 and reason!='improved':
        k=hand_plan.prefer(moves,choices,costs,means,payoff)
        if k is not None:
            best=k
            reason='improved'
            gain=float(means[k]-means[0])
            if trace is not None:
                trace.update(criterion='hand_plan',selected=labels[k],
                             plan_before=costs[base],plan_after=costs[choices[k]])
    if threatened and (full or trials>=24):
        risk=exits/covered
        if live_policy and not full:
            rates=control.short_exit_rates(seat,info.card_play_action_seq,[moves[j] for j in choices],
                                           pools,sizes,known)
            if rates is not None:
                risk=np.array(rates)
                if trace is not None:
                    trace['exit_basis']='uniform_splits'
        if trace is not None:
            trace['exit_risk']=list(zip(labels,risk.tolist()))
        if reason!='improved' and (not live_policy or full or finish_sample):
            k=control.block(info.player_hand_cards,[moves[j] for j in choices],means,
                            risk,payoff if points else None)
            if k is not None:
                best=k
                reason='improved'
                gain=float(means[k]-means[0])
                if trace is not None:
                    trace.update(criterion='block_exit',selected=labels[k])
    if verified and not full and reason=='improved' and (
            not finish_sample or trials<check_min or stop.is_set()):
        reason='unverified'
    if check and reason=='improved' and trials>=check_min and not stop.is_set():
        count=64 if threatened or short_partner or moves[choices[best]] in bombs else 48
        checks=sampled_deals(pools,sizes,seat,known,count,evidence,seed=101501)
        n,net=confirm_change(info,seat,[base,choices[best]],checks,count,depth,deadline,stop,pool)
        if trace is not None:
            trace.update(check_trials=n,check_net=net)
        # A reversal on other replies is evidence against overriding the
        # original move. A timeout alone is not evidence of a reversal.
        if n>=24 and net<0:
            reason='reply_conflict'
        elif verified and (n<24 or net<=0 or stop.is_set()):
            reason='unverified'
    if trace is not None:
        trace.update(reason=reason,gain=gain,margin=float(margin),
                     means=[(show(moves[j]) or '不出',float(v)) for j,v in zip(choices,means)])
    pick=choices[best] if reason=='improved' else base
    if strategic and trace is not None and (full or trials>=24):
        trace['continuation']=routes[pick].summary()
        trace['initiative']={label:[routes[j].leads,routes[j].turns] for j,label in zip(choices,labels)}
    note=f'遍历 {covered} 种' if full else f'推演 {trials} 组'
    return show(moves[pick]) or '不出',note
