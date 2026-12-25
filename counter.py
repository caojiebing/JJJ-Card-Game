from collections import Counter
from functools import lru_cache

import cv2
import numpy as np
from table_image import table_pixels

from engine import DATA, DECK, BAR_RANKS as RANKS, cards, get_move_type

LABELS = ('王','2','A','K','Q','J','10','9','8','7','6','5','4','3')
with np.load(DATA/'seat_digits.npz') as data:
    seat_digits=data['digits'].astype(np.float32)/255


def seat_number(area):
    b,g,r=cv2.split(area.astype(np.int16))
    value=_seat_value(b,g,r,0)
    if value is not None:
        return value
    # Video compression can thin the blue strokes. Require two agreeing reads.
    retry=_seat_value(b,g,r,-10)
    if retry and retry==_seat_value(b,g,r,-20):
        return retry
    # Resizing twice blurs the thin strokes, especially on the right seat.
    # Reject conflicting readings, including a lost leading digit.
    sharp=2*area.astype(np.int16)-cv2.GaussianBlur(area,(5,5),1)
    channels=cv2.split(sharp)
    votes=[_seat_value(*channels,d) for d in (-20,-15,-10,-5,0,5,10)]
    valid=[v for v in votes if v]
    if len(valid)>=3 and len(set(valid))==1 and retry in (None,valid[0]):
        return valid[0]
    return None


def _seat_value(b,g,r,offset):
    mask=((b>155+offset)&(g>100+offset)&(r>70+offset)&(b-r>15)).astype(np.uint8)
    boxes=sorted((x,y,w,h) for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]
                 if 14<=h<=21 and 3<=w<=14 and 3<=y<=12 and n>20)
    if len(boxes) not in (1,2):
        return None
    value=0
    for x,y,w,h in boxes:
        glyph=cv2.resize(mask[y:y+h,x:x+w].astype(np.float32),(14,22),
                         interpolation=cv2.INTER_AREA)
        errors=np.mean(abs(seat_digits-glyph),axis=(1,2))
        digit=int(errors.argmin())
        if errors[digit]>.16 or np.partition(errors,1)[1]-errors[digit]<.022:
            return None
        value=value*10+digit
    return value


def read_seat_digits(image,seat):
    """Keep a valid seat even when the other avatar is obscured."""
    if seat<0:
        return None
    table=table_pixels(image)
    if len(table)<745:
        return None
    values=[]
    for side,x in enumerate((34,1312),1):
        n=seat_number(table[146:183,x:x+56])
        values.append(n if n and n<=(20 if seat==side else 17) else None)
    return tuple(values) if any(values) else None


def read_seats(image,seat,bar=None):
    values=read_seat_digits(image,seat)
    if not values or not all(values):
        return None
    if bar is not None and (len(bar)!=14 or sum(values)!=sum(bar)):
        return None
    return values


# Legacy recordings only. A live game needs no header or rank templates.
@lru_cache(1)
def legacy_templates():
    with np.load(DATA/'digits.npz') as data:
        return data['header'],data['digits']


def read_bar(image):
    """Return 14 full counts, 5 compact counts, or None. 炸 is not a rank."""
    table=table_pixels(image)
    if len(table)<745:
        return None
    header,digits=legacy_templates()
    panel=table[:88,455:1070]
    strip=panel[:,:,2]
    match=cv2.matchTemplate(strip,header,cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y)=cv2.minMaxLoc(match)
    compact=score<.75
    if compact:
        # Compact mode has the same header glyphs at a wider pitch.
        marks=[]
        for i in range(5):
            center=210+i*45
            tile=header[:,i*41:i*41+28]
            _,quality,_,(_,top)=cv2.minMaxLoc(cv2.matchTemplate(
                strip[6:55,center-22:center+22],tile,cv2.TM_CCOEFF_NORMED))
            if quality<.73:
                return None
            marks.append(top+6)
        if max(marks)-min(marks)>3:
            return None
        y=int(np.median(marks))
    if y+53>len(strip):
        return None
    result=[]
    for i in range(5 if compact else len(LABELS)):
        center=210+45*i if compact else x+14+i*41
        cell=strip[y+25:y+53,center-14:center+14]
        if cell.shape!=(28,28):
            return None
        scores=[cv2.matchTemplate(cell,t,cv2.TM_CCOEFF_NORMED).max() for t in digits]
        best=int(np.argmax(scores))
        # Exhausted ranks are dimmed. Confirm borderline zeros independently
        # in the green channel, without relaxing the other digits.
        if best==0 and scores[0]>=.55 and cell.max()<105:
            green=panel[y+25:y+53,center-14:center+14,1]
            gs=[cv2.matchTemplate(green,t,cv2.TM_CCOEFF_NORMED).max() for t in digits]
            if gs[0]>=.58 and gs[0]-max(gs[1:])>.04:
                result.append(0)
                continue
        if scores[best]<.64 or scores[best]-sorted(scores)[-2]<.045:
            return None
        result.append(best)
    if result[0]>2 or sum(result)>37:
        return None
    return tuple(result)


class CardCounter:
    def __init__(self):
        self.clear()

    def clear(self):
        self.seat=-1
        self.counts=None
        self.estimated=False
        self.last_hand=None
        self.last_moves=[None,None]
        self.pending=None
        self.compact=None
        self.unstable=False

    def update(self, frame, bar=None):
        values,seat,state=frame
        compact=bar if bar is not None and len(bar)==5 else None
        if compact:
            bar=None
        hand,left,right=values
        if seat<0:
            if not hand or len(hand)==17 or '?' in ''.join(values):
                self.clear()
            return
        if self.seat!=seat:
            self.clear()
            self.seat=seat
        if not hand:
            if not bar and not compact:
                self.clear()
            return
        if '?' in ''.join(values):
            # Never leave an estimate from bidding on the screen. The game's
            # own counter can still be read while a rank is obscured.
            self.unstable=True
            self.estimated=False
            key=('uncertain',bar,compact)
            self.compact=None
            if compact is None:
                self.counts=None
            if compact and self.pending==key:
                self.compact=compact
                self.counts=compact+(self.counts[5:] if self.counts else (None,)*9)
                self.estimated=True
            if bar is not None and self.pending==key and sum(bar)<=(34 if seat==0 else 37):
                self.counts=bar
                self.unstable=False
                self.last_moves=[left,right]
            self.pending=key
            return
        current=Counter(cards(hand))
        if current-DECK or len(hand)>(20 if seat==0 else 17):
            return
        key=(values,bar,compact)
        if self.pending!=key:
            self.pending=key
            return
        if self.last_hand is not None and current-self.last_hand:
            self.clear()
            self.seat=seat
        self.last_hand=current
        self.unstable=False
        available=DECK-current
        limits=(available[20]+available[30],)+tuple(available[r] for r in RANKS)
        if bar is not None and all(n<=m for n,m in zip(bar,limits)) and sum(bar)<=(34 if seat==0 else 37):
            self.counts=bar
            self.compact=None
            self.estimated=False
            self.last_moves=[left,right]
            return
        if self.counts is None or None in self.counts:
            # Joining midgame: a deck minus the current hand overstates the
            # remaining cards. Only show counts that can be established.
            if len(hand)<(20 if seat==0 else 17) and (compact or self.compact):
                self.counts=(compact or self.compact)+(None,)*9
                self.compact=compact or self.compact
                self.estimated=True
                self.last_moves=[left,right]
                return
            if compact and any(n>m for n,m in zip(compact,limits)):
                self.counts=None
                self.compact=compact
                return
            self.counts=limits
        self.estimated=True
        # A card leaving our own hand was already excluded from the original count.
        for side,move in enumerate((left,right)):
            if '?' in move or move==self.last_moves[side]:
                continue
            if not move:
                self.last_moves[side]=''
                continue
            played=cards(move)
            if get_move_type(played)['type']==15:
                continue
            delta=Counter(played)
            prior=self.last_moves[side]
            if prior and '?' not in prior and move.startswith(prior):
                # A long play is revealed in stages. Only deduct newly visible
                # ranks while the same player's cards remain on screen.
                delta-=Counter(cards(prior))
            if prior and prior.startswith(move):
                continue
            deduct=(delta[20]+delta[30],)+tuple(delta[r] for r in RANKS)
            remaining=tuple(n-d for n,d in zip(self.counts,deduct))
            if min(remaining)>=0:
                self.counts=remaining
                self.last_moves[side]=move
        if compact and all(n<=m for n,m in zip(compact,limits)):
            self.counts=compact+self.counts[5:]
            self.compact=compact
            for side,move in enumerate((left,right)):
                if move and set(move)<=set('DX2AKQ'):
                    self.last_moves[side]=move
        else:
            self.compact=None


class LocalCounter:
    """Rebuild from actual plays. Repeated scans never subtract a card twice."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.counts=None
        self.sizes=None
        self.issue=''
        self.estimated=False
        self.played=((),(),())

    def record(self,seat,history,current,observed=None,gaps=False):
        hand,left,right=current
        played=[[],list(left),list(right)]
        for r,l,mine in history:
            played[0].extend(mine)
            played[1].extend(l)
            played[2].extend(r)
        self.played=tuple(tuple(m) for m in played)
        seen=Counter(hand)
        for move in played:
            seen.update(move)
        sizes=tuple((20 if seat==i else 17)-len(played[i]) for i in (1,2))
        self.issue=''
        if gaps:
            self.issue='出牌记录有缺失'
        elif len(hand)+len(played[0])!=(20 if seat==0 else 17):
            self.issue='我方手牌与出牌记录不符'
        elif observed and any(n and n!=sizes[i] for i,n in enumerate(observed)):
            self.issue=f'左右家张数不符 · 已记 {sizes[0]}/{sizes[1]}，画面 {observed[0] or "–"}/{observed[1] or "–"}'
        self.estimated=bool(self.issue)
        if seen-DECK or min(sizes)<1:
            self.issue="已出牌与牌组冲突"
            self.counts=self.sizes=None
            self.estimated=True
            return
        pool=DECK-seen
        if sum(pool.values())!=sum(sizes) or len(hand)+sum(map(len,played))+sum(sizes)!=54:
            self.issue=self.issue or '54张牌总数不符'
            self.estimated=True
        self.counts=(pool[20]+pool[30],)+tuple(pool[r] for r in RANKS)
        self.sizes=None if self.estimated else sizes
