from collections import Counter

import cv2
import numpy as np

from engine import DATA, DECK, BAR_RANKS as RANKS, cards, get_move_type

LABELS = ('王','2','A','K','Q','J','10','9','8','7','6','5','4','3')
with np.load(DATA/'seat_digits.npz') as data:
    seat_digits=data['digits'].astype(np.float32)/255


def seat_number(area):
    b,g,r=cv2.split(area.astype(np.int16))
    mask=((b>155)&(g>100)&(r>70)&(b-r>15)).astype(np.uint8)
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


def read_seats(image,seat,bar):
    # A full bar counts exactly the cards in the other two hands.
    if seat<0 or not bar or len(bar)!=14:
        return None
    table=cv2.resize(image,(1400,round(len(image)*1400/image.shape[1])))[-789:]
    left,right=(seat_number(table[146:183,x:x+56]) for x in (34,1312))
    if not left or not right or left+right!=sum(bar):
        return None
    if left>(20 if seat==1 else 17) or right>(20 if seat==2 else 17):
        return None
    return left,right
with np.load(DATA/'digits.npz') as data:
    header = data['header']
    digits = data['digits']


def read_bar(image):
    """Return 14 full counts, 5 compact counts, or None. 炸 is not a rank."""
    h=round(len(image)*1400/image.shape[1])
    if h<745:
        return None
    panel=cv2.resize(image,(1400,h))[-789:][:88,455:1070]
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

