"""Track the table between stable model inputs. All moves use DouZero ranks."""
from collections import Counter

from engine import cards, get_move_type
from endgame import legal


def follows(move,target):
    return not move or (get_move_type(move)['type']!=15 and
                        (not target or tuple(move) in legal(tuple(move),tuple(target))))


def valid_transition(last,rows,current):
    """Check plays and the reset of the lead after two passes."""
    _,left,right=last
    target=left or right
    passed=int(bool(right and not left))
    moves=[rows[0][2]]
    for row in rows[1:]:
        moves.extend(row)
    moves.extend((current[2],current[1]))
    for move in moves:
        if not move:
            if not target:
                return False
            passed+=1
            if passed==2:
                target=[]
            continue
        if not follows(move,target):
            return False
        target=move
        passed=0
    return True


class ActionTrail:
    def __init__(self):
        self.completed=[]
        self.snapshots=[]
        self.visible=None
        self.hint=None

    def observe(self,frame,sizes,stable):
        values,_,state=frame
        if '?' in ''.join(values):
            return
        hand,left,right=map(cards,values)
        if state=='play' and (left or right):
            # A quick response may leave only one frame with enabled buttons.
            self.hint=(hand,left,right)
        if state!='wait' or not stable:
            return
        if not left and not right:
            if self.visible:
                self.completed.append((*self.visible,self.hint))
            self.visible=self.hint=None
        elif follows(right,[]) and follows(left,right):
            # The right play can fade first while the left response stays put.
            if self.visible and left and not right:
                old_hand,old_left,old_right,_=self.visible
                if old_hand==hand and old_left==left and old_right:
                    return
            self.visible=(hand,left,right,sizes)
            if sizes and all(sizes) and self.visible not in self.snapshots:
                self.snapshots.append(self.visible)

    def missed_pass(self,last,current,sizes,remaining):
        """Prove one skipped forced pass even if the table never went blank."""
        if not sizes or not remaining or not all(remaining):
            return
        hand,left,right=current
        if Counter(hand)-Counter(last[0]):
            return
        # Counts immediately before the two currently visible actions.
        expected=(remaining[0]+len(left),remaining[1]+len(right))
        if expected==sizes:
            return
        lost=sorted((Counter(last[0])-Counter(hand)).elements())
        candidates=[]
        for before,l,r,digits in self.snapshots:
            if (before!=hand or digits!=expected or
                    digits!=(sizes[0]-len(l),sizes[1]-len(r))):
                continue
            if legal(tuple(before),tuple(l or r))!=((),):
                continue
            rows=[(last[2],last[1],lost),(r,l,[])]
            if valid_transition(last,rows,current) and rows not in candidates:
                candidates.append(rows)
        if len(candidates)==1:
            return candidates[0]

    def build(self,last,current,sizes):
        """Commit only action sequences supported by stable table transitions."""
        hand,old_l,old_r=last
        rows=[]
        r,l=old_r,old_l
        left_size,right_size=sizes or (None,None)
        for before,left,right,observed,hint in self.completed:
            if (not left or left==l) and (not right or right==r):
                continue  # The old lead fading, not a new action.
            if Counter(before)-Counter(hand):
                continue
            lost=sorted((Counter(hand)-Counter(before)).elements())
            updated=(left_size-len(left),right_size-len(right)) if left_size is not None else (None,None)
            verified=bool(observed and any(n and m for n,m in zip(observed,(left,right)))
                          and all(not n or n==k for n,k in zip(observed,updated)))
            # A witnessed fast turn or a forced pass followed by a new lead.
            quick=hint==(before,left,right)
            forced=legal(tuple(before),tuple(left or right))==((),)
            # A stable overcall followed by a cleared table also establishes
            # both plays if neither is a stale card and we had no legal reply.
            witnessed=left and right and left!=l and right!=r and follows(left,right)
            if not quick and not (forced and (verified or (witnessed and not observed))):
                continue
            if not quick and (left,right)==current[1:]:
                continue
            left_size,right_size=updated
            rows.append((r,l,lost))
            hand,r,l=before,right,left
        lost=sorted((Counter(hand)-Counter(current[0])).elements())
        rows.append((r,l,lost))
        return rows
