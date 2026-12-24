from collections import Counter
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
if not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(Path(__file__).parent/'upstream'))
from douzero.env.game import GameEnv, RealCard2EnvCard, EnvCard2RealCard, AllEnvCard, bombs
from douzero.env.env import get_obs
from douzero.env.move_detector import get_move_type
from endgame import evaluate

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

# NumPy implementation of upstream/douzero/dmc/models.py. All actions share history.
def scores(role, obs):
    w = weights(role)
    h = c = np.zeros(128,np.float32)
    bias = w['lstm.bias_ih_l0'] + w['lstm.bias_hh_l0']
    for x in obs['z_batch'][0] @ w['lstm.weight_ih_l0'].T + bias:
        gates = x + w['lstm.weight_hh_l0'] @ h
        i,f,g,o = np.split(gates,4)
        c = c/(1+np.exp(-f)) + np.tanh(g)/(1+np.exp(-i))
        h = np.tanh(c)/(1+np.exp(-o))
    a = obs['x_batch']
    a = np.hstack((np.broadcast_to(h,(len(a),128)),a))
    for j in range(1,7):
        key = 'dense%d.'%j
        a = a @ w[key+'weight'].T + w[key+'bias']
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
    return score if score>=minimum else 0


def remaining_cards(unseen, bar):
    """Only narrow the unseen pool when the game counter agrees with known plays."""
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


def late_pools(unseen, bar, sizes):
    """Reject missing, contradictory or incomplete rank counts."""
    if not sizes or not bar or len(bar)!=14 or None in bar or min(sizes)<1:
        return ()
    if sum(sizes)!=sum(bar) or sum(bar)>8:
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


def suggest(hand, left, right, seat, history=(), bar=None, remaining=None):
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
    info.legal_actions = env.get_legal_card_play_actions()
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
    info.other_hand_cards = sorted(remaining_cards(unseen,bar).elements())
    info.num_cards_left_dict = {r:(20 if r=='landlord' else 17)-len(m)
                                for r,m in info.played_cards.items()}
    info.num_cards_left_dict[role] = len(hand)
    reliable=bool(remaining and bar and len(bar)==14 and None not in bar
                  and sum(remaining)==sum(bar)
                  and all(0<n<=info.num_cards_left_dict[p] for p,n in zip((L,R),remaining)))
    if reliable:
        info.num_cards_left_dict[L],info.num_cards_left_dict[R]=remaining
    if min(info.num_cards_left_dict.values())<=0:
        raise HistoryConflict('请检查地主位置和剩余牌')
    info.bomb_num = sum(m in bombs for m in env.card_play_action_seq)
    if hand in info.legal_actions:
        return show(hand)
    if info.legal_actions==[[]]:
        return '要不起'
    finish=safe_finish(hand,info.legal_actions,unseen,bar)
    if finish:
        return show(finish)
    values=scores(role,get_obs(info))
    idx = int(np.argmax(values))
    # When the landlord leads a single with one card left, passing can hand
    # them the next lead. Cover as high as possible without splitting a bomb.
    moves=info.legal_actions
    if (reliable and role!='landlord' and info.num_cards_left_dict['landlord']==1
            and len(info.last_move)==1 and (L if left else R)=='landlord'):
        singles=[m for m in moves if len(m)==1 and hand.count(m[0])<4
                 and not (m[0] in (20,30) and 20 in hand and 30 in hand)]
        if singles:
            idx=moves.index(max(singles))
    # Keep a bomb or rocket intact when another move scores almost as well.
    protected={rank for bomb in bombs if not Counter(bomb)-Counter(hand) for rank in bomb}
    if protected and protected.intersection(moves[idx]) and moves[idx] not in bombs:
        for j in np.argsort(-values):
            if values[idx]-values[j]>.025:
                break
            if not protected.intersection(moves[j]):
                idx=int(j)
                break
    if reliable and len(hand)+sum(remaining)<=15 and len(moves)>1:
        pools=late_pools(unseen,bar,remaining)
        if pools:
            result=evaluate(hand,moves,seat,left,right,pools,remaining[1])
            if result:
                wins,_=result
                if max(wins)>wins[idx]:
                    idx=max(range(len(moves)),key=lambda j:(wins[j],values[j]))
    return show(info.legal_actions[idx]) or '不出'

