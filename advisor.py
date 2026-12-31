import os
import sys

# Workers already run in parallel. Set this before freeze_support and any
# NumPy import so the packaged child processes don't each use every core.
os.environ['OPENBLAS_NUM_THREADS']='1'

if __name__=='__main__':
    from multiprocessing import freeze_support
    freeze_support()

# A double-click on the packaged app selects the original FPDou policy.
# Keep source imports and explicit search launchers on their existing paths.
SEARCH_FLAGS={'--classic-search','--verified-search','--experimental-search','--role-wp','--blend-wp'}
PURE='--pure-fpdou' in sys.argv or (
    getattr(sys,'frozen',False) and SEARCH_FLAGS.isdisjoint(sys.argv[1:]))
SEARCH_PROFILE=('pure' if PURE else 'verified' if '--verified-search' in sys.argv else
                'secure' if '--experimental-search' in sys.argv else 'classic')

import tkinter as tk
import advisor_theme as theme
from advisor_theme import BG, INK, MUTED, ACCENT, SOFT, LINE, FONT, WARN
from threading import Event
from time import perf_counter
from pathlib import Path
from decision_log import DecisionLog, export_logs, VERSION, RESULTS
from datetime import datetime
import logging
import json
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from collections import Counter, deque
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from engine import cards, suggest, get_move_type, show, bid_score, HistoryConflict, LEVELS, deepen
from engine import compare_routes, start_workers, ordered_actions, DECK, BLEND_MODEL, ROLE_MODEL, PURE_MODEL, use_blend
import tempo
import cooperation
import loss_replay
import regression_cases
import settlement
import bidding
from endgame import legal
from action_history import ActionTrail, follows, valid_transition
from vision import capture, read, user, landlord, turn_state, bottom_cards, turn_seconds
from counter import LocalCounter, LABELS, read_seats, read_seat_digits
from jj_recognition import recognize
import jj_recognition
import resnet_policy
import fpdou_policy
from table_image import prepare_table, sidebar_end
from samples import ROOT as SAMPLE_DIR
from samples import Collector
from review import Review, pending
from train_jj import retrain

BLEND_WP='--blend-wp' in sys.argv
BID_POLICY=next((p for p in ('guarded','wp','points','legacy') if '--bid-'+p in sys.argv),None)
MODEL_NAME=PURE_MODEL if PURE else BLEND_MODEL if BLEND_WP else (ROLE_MODEL if '--role-wp' in sys.argv else 'FPDou WP')
APP_TITLE=f'出牌助手 V{VERSION} · {MODEL_NAME}'
if not PURE and SEARCH_PROFILE!='classic':
    APP_TITLE+=' · 严格复核' if SEARCH_PROFILE=='verified' else ' · 实验推演'
if BID_POLICY:
    APP_TITLE+=' · 叫分'+{'wp':'胜率','points':'积分','guarded':'保守','legacy':'经典'}[BID_POLICY]


def inspect_table(image=None):
    if image is None:
        image=capture()
    image=prepare_table(image)
    return analyze_table(image,read(image))


def analyze_table(image,templates,cache=None):
    return read_frame(image,templates,cache)[0]


def read_frame(image,templates,cache=None):
    state=turn_state(image)
    seat=-1 if state.startswith('bid') else landlord(image)
    if state=='settled':
        return (('','',''),seat,state),''
    bottom=bottom_cards(image) if seat>=0 else ''
    if state=='wait' and seat>=0 and len(templates[0])==17:
        reveal=jj_recognition.revealed_bottom(image)
        if reveal:
            hand,_,_=recognize(image,templates,seat,cache,bidding=True)
            if (hand==templates[0] and '?' not in hand and not Counter(cards(hand+reveal))-DECK
                    and (not bottom or cards(bottom)==cards(reveal))):
                return ((hand,'',''),seat,state),reveal
    # Unknown buttons should not prevent reading a dealt hand. Avoid
    # running the detector continuously on an empty lobby.
    waiting=seat<0 and state=='wait' and len(image)>=745 and not any(templates[1:])
    hand_visible=waiting and (bool(templates[0]) or np.mean(image[-210:-120,180:1220,1]>175)>.45)
    values=recognize(image,templates,seat,cache,bidding=state.startswith('bid') or hand_visible)
    if waiting and len(values[0])==17:
        bottom=bottom_cards(image)
    return (values,seat,state),bottom


def screenshot_table(image):
    # A full desktop capture may include the assistant and other windows.
    # Locate the white mini-program title bar and verify the table below it.
    white=(image.min(axis=2)>246).astype(np.uint8)
    boxes=cv2.connectedComponentsWithStats(white)[2][1:].tolist()
    for x,y,w,h,n in sorted(boxes,key=lambda box:-box[2]):
        if w<500 or not .025<h/w<.105 or n<w*h*.75:
            continue
        # A desktop capture may clip part of the left payment panel.
        content=image[y+h:min(len(image),y+h+round(w*9/16)),x:x+w]
        edge=sidebar_end(content)
        bottom=y+h+round((w-edge)*9/16)
        if bottom>len(image)+3:
            continue
        area=image[y:bottom,x:x+w]
        table=prepare_table(area)
        if landlord(table)>=0 or turn_state(table).startswith(('bid','settled')):
            return area
    return image


LEVEL_FILE=SAMPLE_DIR.parent/'strength.txt'
# Keep engine IDs stable for saved preferences and decision logs.
VISIBLE_LEVELS=(1,2,4)


def saved_level():
    try:
        n=int(LEVEL_FILE.read_text(encoding='ascii'))
        if n in VISIBLE_LEVELS:
            return n
        if n in (0,3):
            return 1 if n==0 else 4
    except (OSError,ValueError):
        pass
    return 2


def display_move(move):
    if move=='不出':
        return '建议过牌'
    return move if move=='要不起' else '出 '+move


class Opening:
    """Collect the pre-play reveal only. Never infer a bottom from later tricks."""
    def __init__(self):
        self.hand=None
        self.first=''
        self.pair=''
        self.last=''
        self.started=None
        self.done=False

    def observe(self,frame,templates,accepted,now):
        (hand,left,right),seat,state=frame
        if self.done or seat<0:
            return
        if self.started is not None and now-self.started>9:
            self.done=True
            return
        if state=='forced' or (state=='play' and accepted):
            self.done=True
        if seat==0 and accepted and self.hand and len(hand)==20 and '?' not in hand:
            self.done=True
            full=Counter(cards(hand))
            extra=full-Counter(self.hand)
            if sum(extra.values())==3 and not full-DECK:
                return tuple(sorted(extra.elements()))
        if self.done or state!='wait' or not templates or len(templates[0])!=17 or '?' in templates[0]:
            return
        if accepted and hand==templates[0] and not self.hand:
            self.hand=cards(hand)
            self.started=now
        if (not self.hand or seat==0 or cards(templates[0])!=self.hand or any(templates[1:])
                or '?' in left+right or hand not in ('?',templates[0])):
            return
        # The animation enters the two overlapping recognition rows as
        # 1+0, 2+0, 2+1, then fades. A second sighting verifies the last rank.
        if not self.first and len(left)==1 and not right:
            self.first=left
        elif self.first and len(left)==2 and left.startswith(self.first) and not right:
            self.pair=left
        elif self.pair and len(right)==1:
            if not self.last and left==self.pair:
                self.last=right
            elif self.last:
                self.done=True
                ranks=self.pair+self.last
                if (right==self.last and left in ('',self.pair,self.pair[1])
                        and not set(ranks)&set('XD') and not Counter(self.hand+cards(ranks))-DECK):
                    return tuple(cards(ranks))


def score_live(current,seat,history,bar,remaining,bottom):
    """Worker receives a private snapshot. Tk and the live session stay on the UI thread."""
    trace={}
    started=perf_counter()
    move=suggest(*current,seat,history,bar,remaining,trace=trace,bottom=bottom,pure=True)
    trace['inference_ms']=round((perf_counter()-started)*1000)
    return display_move(move),trace


class Advisor:
    def __init__(self):
        self.pending_score=None
        self.counter=LocalCounter()
        self.reset()

    def cancel_score(self):
        if self.pending_score is not None:
            self.pending_score[0].cancel()
            self.pending_score=None

    def poll_score(self,trace):
        future,started=self.pending_score
        if not future.done():
            return self.message
        self.pending_score=None
        try:
            self.message,data=future.result()
            self.decision=data
        except HistoryConflict:
            self.gaps=self.incomplete=self.blocked=True
            self.issue='已出牌冲突'
            self.analysis_counts=(None,self.last_sizes)
            self.message='牌序异常，请核对'
            data=dict(reason='invalid_transition',invalid_transition=True)
        except Exception:
            logging.exception('纯模型推理失败')
            self.message='推理失败，请核对'
            data=dict(reason='inference_error')
        data.update(issue=self.issue,quick_ms=round((perf_counter()-started)*1000))
        if trace is not None:
            trace.update(data)
        return self.message

    def reset(self):
        self.cancel_score()
        self.counter.clear()
        self.seat=-1
        self.completed_bid_hand=None
        self.opening=Opening()
        self.history=[]
        self.bottom=()
        self.pending_bottom=''
        self.bottom_reads=0
        self.bottom_proven=False
        self.used_bottom=()
        self.decision=None
        self.issue=''
        self.plan=[]
        self.analysis_counts=None
        self.last=None
        self.last_frame=None
        self.last_sizes=None
        self.last_observed=None
        self.blocked=False
        self.repair=None
        self.gaps=False
        self.incomplete=False
        self.observed=[set(),set()]
        self.trail=ActionTrail()
        self.previous=None
        self.forced_values=None
        self.between=False
        self.message='等待发牌'

    def observe_bottom(self,value):
        self.bottom_reads=self.bottom_reads+1 if value and value==self.pending_bottom else 1
        self.pending_bottom=value
        if not value or self.bottom_proven or self.bottom_reads<(3 if self.bottom else 2):
            return
        candidate=tuple(cards(value))
        if len(candidate)!=3 or candidate==self.bottom or Counter(candidate)-DECK:
            return
        if self.last:
            # Reconstruct the landlord's possible initial cards. Reject a
            # replacement that would duplicate a card held by either farmer.
            hand,left,right=self.last
            played=[[],list(left),list(right)]
            for r,l,mine in self.history:
                for pile,move in zip(played,(mine,l,r)):
                    pile.extend(move)
            own=Counter(hand+played[0])
            possible=own if self.seat==0 else DECK-own-Counter(played[3-self.seat])
            if Counter(candidate)-possible:
                return
        self.bottom=candidate

    def recover_moves(self,left,right,remaining):
        # A play can disappear before the local buttons light up. Only use a
        # rank sequence actually seen and confirmed by that seat's card loss.
        moves=[left,right]
        if remaining:
            initial=tuple(20 if self.seat==pos else 17 for pos in (1,2))
            for i,move in enumerate(moves):
                if not remaining[i]:
                    continue
                lost=(self.last_sizes or initial)[i]-remaining[i]
                if lost<=0 or len(move)>=lost:
                    continue
                matches=[m for m in self.observed[i] if len(m)==lost and m.startswith(move)]
                if len(matches)==1:
                    moves[i]=matches[0]
        return tuple(moves)

    def preview(self,values,remaining):
        # Project the visible part of the next turn without committing animations.
        hand,left,right=map(cards,values)
        if not self.last:
            self.counter.record(self.seat,self.history,(hand,left,right),remaining,self.gaps)
            return
        old,old_left,old_right=self.last
        if Counter(hand)-Counter(old):
            return
        mine=sorted((Counter(old)-Counter(hand)).elements())
        moves=[left,right]
        for i,prior in enumerate((old_left,old_right)):
            if remaining and remaining[i] and self.last_sizes:
                lost=self.last_sizes[i]-remaining[i]
                if lost==0:
                    moves[i]=[]
                elif lost!=len(moves[i]):
                    options=[m for m in self.observed[i] if len(m)==lost]
                    if len(options)!=1:
                        return
                    moves[i]=cards(options[0])
            elif moves[i]==prior:
                moves[i]=[]
            elif not moves[i] and self.observed[i]:
                return
        history=self.history+self.trail.build(self.last,(hand,*moves),self.last_sizes)
        self.counter.record(self.seat,history,(hand,*moves),remaining,self.gaps)

    def update(self, frame, bar=None, remaining=None, *, instant=False, trace=None, executor=None, preview_bid=False):
        values,seat,state=frame
        if self.pending_score and self.last_frame!=frame:
            self.cancel_score()
        hand,left,right=values
        preview=(preview_bid and state=='wait' and self.seat<0 and seat<0
                 and len(hand)==17 and not left and not right)
        if preview and hand==self.completed_bid_hand:
            # Once the buttons disappear a lower opening bid is misleading.
            self.previous=None
            return '等待确认地主'
        if state.startswith('bid') or preview:
            if self.seat>=0:
                self.reset()
            if len(hand)!=17 or '?' in hand:
                self.previous=None
                return '等待手牌完整'
            if self.previous!=frame:
                self.previous=frame
                return '识别中'
            try:
                minimum=1 if preview else int(state[-1])
                policy=BID_POLICY or ('points' if SEARCH_PROFILE in ('points','control','planning','tempo','team','secure')
                                      else 'wp' if SEARCH_PROFILE=='combined' else 'legacy')
                score=bidding.choose(cards(hand),minimum,policy,trace)
            except ValueError:
                self.previous=None
                return '请核对叫分手牌'
            if preview:
                # The enabled floor is unknown. Do not log this as a turn
                # or imply that the player can still bid this amount.
                if trace is not None:
                    trace['bid_preview']=score
                return f'叫分参考 · 最多 {score} 分' if score else '叫分参考 · 不叫地主'
            self.completed_bid_hand=hand
            if trace is not None:
                trace.update(bid_minimum=minimum,bid_suggestion=score)
            return f'建议叫 {score} 分' if score else '建议不叫'
        if state=='settled':
            if self.seat>=0:
                self.reset()
            return '本局结束'
        if not hand or seat<0:
            self.previous=None
            if not hand or (seat<0 and len(hand)==17):
                self.reset()
            return '等待发牌' if not hand else '等待确认地主'
        if seat!=self.seat:
            self.reset()
            self.seat=seat
        if self.last:
            self.trail.observe(frame,remaining,self.previous==frame)
        if state=='forced' and not (left or right) and not self.last:
            return '等待你的回合'
        if state=='wait':
            if self.last or seat>0:
                for side,move in enumerate((left,right)):
                    if move and '?' not in move and get_move_type(cards(move))['type']!=15:
                        self.observed[side].add(move)
            # A short forced pass may end before a second row is revealed.
            if self.forced_values and '?' not in ''.join(values):
                old_hand,old_left,old_right=self.forced_values
                if hand==old_hand and old_left and left.startswith(old_left):
                    if len(left)>len(old_left) and get_move_type(cards(left))['type']!=15:
                        self.forced_values=(hand,left,old_right)
                        self.last=tuple(map(cards,self.forced_values))
                else:
                    self.forced_values=None
            if self.previous==frame and '?' not in ''.join(values):
                self.preview(values,remaining)
            self.between=True
            self.previous=frame
            return '等待你的回合'
        if '?' in ''.join(values):
            self.previous=None
            return '牌面不清，请核对'
        if self.previous!=frame:
            self.previous=frame
            if state!='forced':
                return '识别中'
        recovered=None
        if self.between and self.last and not self.gaps and not self.incomplete:
            recovered=self.trail.missed_pass(self.last,tuple(map(cards,values)),self.last_sizes,remaining)
        if self.between and not recovered:
            left,right=self.recover_moves(left,right,remaining)
            if trace is not None and values[1:]!=(left,right):
                trace['recovered']=(left,right)
            values=hand,left,right
        # Preserve a verified faded play across repeated scans of the same
        # raw frame, including a late bottom-card correction.
        current=self.last if self.last_frame==frame and not self.between else tuple(map(cards,values))
        h,l,r=current
        if current==self.last and not self.between and self.last_observed:
            remaining=tuple(n or old for n,old in zip(remaining or (None,None),self.last_observed))
        same_counts=not remaining or not self.last_sizes or all(
            not n or n==self.last_sizes[i] for i,n in enumerate(remaining))
        recalculating=instant and (self.bottom!=self.used_bottom or (remaining and (not same_counts or (not self.last_sizes and remaining!=self.last_observed))))
        if self.message=='思考中' and not self.pending_score:
            recalculating=True
        if self.blocked and self.last==current and same_counts:
            return self.message
        self.blocked=False
        if self.last==current and same_counts and not recalculating and not (
                self.gaps and not self.decision and state=='play' and self.message!='记录不全，请核对'):
            if self.between or self.counter.counts is None:
                self.counter.record(seat,self.history,current,self.last_sizes,self.gaps)
            # A grey button animation may briefly look like a forced pass.
            # Re-evaluate when the playable buttons appear, without logging
            # the same three players twice.
            self.between=False
            if self.forced_values and state=='play':
                self.forced_values=None
            elif self.pending_score:
                return self.poll_score(trace)
            else:
                return self.message
        self.cancel_score()
        before=Counter(self.last[0]) if self.last else Counter()
        after=Counter(h)
        if (self.last and self.last[1:]==(l,r) and after<before and same_counts
                and (state=='forced' or not self.between)):
            # Our cards have disappeared but the previous table is still up.
            # Wait for the next turn before committing the actual difference.
            self.between=True
            self.previous=None
            return '等待你的回合'
        self.forced_values=values if state=='forced' else None
        if self.last and (after<before or (not same_counts and self.last[1:]!=(l,r))):
            self.between=True
        if self.last:
            if after-before:
                if trace is not None:
                    trace['history_reset']='hand_changed'
                self.history.clear()
                self.bottom=()
                self.pending_bottom=''
                self.bottom_proven=False
                self.gaps=False
            elif self.between and (self.last!=current or not same_counts):
                rows=recovered or self.trail.build(self.last,current,self.last_sizes)
                if trace is not None:
                    trace['inferred_play']=show(rows[0][2]) or '不出'
                valid=valid_transition(self.last,rows,current)
                if valid:
                    check=LocalCounter()
                    check.record(seat,self.history+rows,current,remaining)
                    valid=check.counts is not None and (len(rows)==1 or not check.estimated)
                if valid:
                    self.history.extend(rows)
                    if len(rows)>1 and trace is not None:
                        trace['extra_turns']=[[show(m) for m in row] for row in rows[1:]]
                else:
                    self.gaps=self.blocked=True
        if not follows(r,[]) or not follows(l,r):
            self.gaps=self.blocked=True
        self.observed=[set(),set()]
        self.trail=ActionTrail()
        self.between=False
        self.plan=[]
        if not remaining and self.incomplete and self.last_sizes and self.last:
            # Losing the seat digits cannot repair an earlier missing play.
            self.gaps=True
        self.counter.record(seat,self.history,current,remaining,self.gaps)
        if trace is not None and self.last==current and self.used_bottom!=self.bottom:
            trace['bottom_updated']=True
        self.used_bottom=self.bottom
        self.issue=self.counter.issue
        self.incomplete=self.counter.estimated
        self.last_observed=remaining
        self.last_sizes=remaining if remaining and all(remaining) else self.counter.sizes
        bar=None if self.incomplete else self.counter.counts
        remaining=self.last_sizes
        self.analysis_counts=(bar,remaining)
        if self.blocked or self.counter.counts is None:
            self.blocked=True
            self.issue=self.counter.issue if self.counter.counts is None else '出牌顺序或牌型冲突'
            if trace is not None:
                trace.update(reason='invalid_transition',invalid_transition=True)
            message='牌序异常，请核对'
        elif PURE and instant and self.incomplete and state=='play':
            # No reliable unseen-card plane can be formed after a gap.
            if trace is not None:
                trace['reason']='missing_history'
            message='记录不全，请核对'
        elif state=='forced':
            if trace is not None:
                trace['reason']='forced_button'
            message='要不起'
        elif PURE and executor is not None:
            started=perf_counter()
            snapshot=deepcopy((current,seat,self.history,bar,remaining,self.bottom))
            self.pending_score=(executor.submit(score_live,*snapshot),started)
            if trace is not None:
                trace['reason']='inference_pending'
            message='思考中'
        else:
            try:
                move=suggest(h,l,r,seat,self.history,bar,remaining,
                             plan=self.plan if instant else None,trace=trace,bottom=self.bottom,blend=use_blend(MODEL_NAME,seat),pure=PURE,
                             secure=SEARCH_PROFILE in ('classic','verified','secure') and not self.gaps and not self.incomplete)
                message=display_move(move)
            except HistoryConflict:
                # Never delete a committed turn just to make an OCR conflict disappear.
                self.gaps=self.incomplete=self.blocked=True
                self.plan=[]
                self.issue='已出牌冲突'
                self.analysis_counts=(None,remaining)
                if trace is not None:
                    trace.update(reason='invalid_transition',invalid_transition=True)
                message='牌序异常，请核对'
        if trace is not None:
            trace['issue']=self.issue
        self.decision=trace if trace and trace.get('positions') else None
        self.last=current
        self.last_frame=frame
        self.message=message
        return message


def timely_search(data,seconds,elapsed_ms):
    if seconds is not None:
        return seconds>=4
    if not data.get('clock_missing'):
        return False
    if data.get('reason') in ('forced_finish','endgame'):
        return elapsed_ms<=1000
    if data.get('reason')!='improved':
        return False
    if data.get('mode')=='enumerate':
        return elapsed_ms<=1000 and data.get('possible',0)>0 and data.get('covered')==data['possible']
    # With no clock, never use unconfirmed samples or a late change.
    return bool(elapsed_ms<=2250 and data.get('mode')=='sample' and data.get('finish_sample')
                and data.get('trials',0)>=96 and data.get('check_trials',0)>=24
                and data.get('check_net',0)>=2 and data.get('gain',0)>=max(.08,data.get('margin',0)+.01))


def scan_window(collect=False,cache=None,read_result=False):
    image=prepare_table(capture(window_only=True) if collect else capture())
    if len(image)<745:
        raise ValueError('未定位牌桌，请检查窗口布局')
    templates=read(image)
    frame,bottom=read_frame(image,templates,cache)
    if frame[2]=='wait' and frame[1]>=0 and frame[0][0] and '?' not in ''.join(frame[0]):
        hand,left,right=map(cards,frame[0])
        target=left or right
        if len(hand)<=20 and get_move_type(target)['type']!=15:
            ordered_actions(tuple(hand),tuple(target))
            if target:
                ordered_actions(tuple(hand),())
    seconds=turn_seconds(image) if frame[2]=='play' else None
    scan=frame,None,image if collect else None,templates,read_seat_digits(image,frame[1]),bottom,seconds
    if read_result and frame[2]=='settled':
        return (*scan,settlement.recognize(image))
    return scan


class Vote:
    """Confirm the latest full observation. Never synthesize a hand from different turns."""
    def __init__(self):
        self.frames=deque(maxlen=5)
        self.reference=None
        self.short_since=None

    def transient(self,frame,now):
        (hand,left,right),seat,state=frame
        if not self.reference or seat<0 or state not in ('play','wait') or not hand:
            self.short_since=None
            return False
        if '?' in hand:
            return False
        (old,l,r),prior,phase=self.reference
        # A confirmed play -> wait or new target is positive evidence of
        # progression. Do not hold a real move just because it was a single.
        # A previous trick can fade out during an already pending wait frame.
        fading=self.short_since is not None and phase==state=='wait' and not (left or right)
        if (prior==seat and phase in ('play','wait') and not (phase=='play' and state=='wait')
                and ((left,right)==(l,r) or fading) and 0<len(old)-len(hand)<=2 and Counter(hand)<Counter(old)):
            if self.short_since is None:
                self.short_since=now
            return now-self.short_since<1.05
        self.short_since=None
        return False

    def accept(self,frame):
        values,seat,state=frame
        if self.frames and self.frames[-1][1:]!=(seat,state):
            self.frames.clear()
        self.frames.append(frame)
        if not values[0] or '?' in ''.join(values) or seat<0:
            return False
        accepted=(len(self.frames)>=2 and self.frames[-2]==frame) or self.frames.count(frame)>=3
        if accepted:
            self.reference=frame
            self.short_since=None
        return accepted

class Window:
    def __init__(self,root):
        self.root=root
        root.title(APP_TITLE)
        root.attributes('-topmost',True)
        root.resizable(False,False)
        theme.configure(root)
        px=lambda n: round(root.winfo_fpixels(f'{n}p'))
        self.icons={k:theme.icon(k,px(12)) for k in ('暂停','恢复','返回实战','详情','收起','设置','强度')}
        self.logo=theme.icon('brand',px(18))
        root.iconphoto(True,self.logo)
        self.live=True
        self.offline=False
        self.trial=False
        self.saved_game=None
        self.confirmed_digits=None
        self.pending_model=None
        self.offline_frame=None
        self.pool=ThreadPoolExecutor(1)
        self.row_cache=jj_recognition.RowCache()
        self.analysis=ThreadPoolExecutor(1)
        self.workers=None
        self.accelerator=None
        self.warm_stop=Event()
        self.replay_pool=ThreadPoolExecutor(1)
        self.loss_stop=Event()
        self.search=None
        self.active_key=None
        self.final_move=None
        self.completed_report=None
        self.stop=Event()
        self.root.bind('<Destroy>',self.shutdown,add='+')
        self.collector=Collector()
        self.vote=Vote()
        self.collect=tk.BooleanVar(value=False)
        self.training=None
        self.job=None
        self.session=Advisor()
        self.events=DecisionLog(SAMPLE_DIR.parent/'logs')
        self.confirmed_seat=-1
        self.last_hand=''
        self.previous_sizes=None
        self.last_clock=None
        self.suspended=None
        self.counter=self.session.counter
        self.model_snapshot=None
        self.snapshot=None
        self.detail=False
        self.fields=[tk.StringVar() for _ in range(3)]
        self.result=tk.StringVar(value='等待发牌')
        self.status=tk.StringVar(value='连接中')
        self.count=tk.StringVar(value='余牌  –')
        self.warning=tk.StringVar()
        self.headline=tk.StringVar(value=self.result.get())
        header=tk.Frame(root,bg=BG,padx=12,pady=6)
        header.pack(fill='x')
        tk.Label(header,image=self.logo,compound='left',text='  JJ Advisor',font=('Segoe UI',11,'bold'),
                 bg=BG,fg=INK).pack(side='left')
        tk.Label(header,textvariable=self.status,bg=BG,fg=MUTED,font=(FONT,9)).pack(side='right')
        self.wave=theme.wave(px(330),px(48))
        self.result_label=tk.Label(root,textvariable=self.headline,bg=SOFT,fg=ACCENT,
            font=(FONT,18,'bold'),image=self.wave,compound='center',bd=0,padx=0,pady=0,
            width=px(330),height=px(48),wraplength=px(318))
        self.result_label.pack(fill='x')
        self.result.trace_add('write',self.result_color)
        self.context=tk.StringVar(value='等待牌桌')
        self.context_label=tk.Label(root,textvariable=self.context,bg=SOFT,fg=MUTED,width=1,anchor='center')
        self.context_label.pack(fill='x',ipady=3)
        seats=tk.Frame(root,bg=BG,pady=5)
        seats.pack(fill='x')
        self.seats=[]
        for i,side in enumerate(('左家','我','右家')):
            seats.columnconfigure(i,weight=1,uniform='seat')
            label=tk.Label(seats,text=side+'  –',width=1,bg=BG,fg=ACCENT if i==1 else INK,
                           font=(FONT,10,'bold'))
            label.grid(row=0,column=i,sticky='ew')
            self.seats.append(label)
        strength=tk.Frame(root,bg=SOFT,padx=12,pady=6)
        strength.pack(fill='x')
        tk.Label(strength,image=self.icons['强度'],compound='left',text='  思考强度',bg=SOFT,fg=INK,font=(FONT,9)).pack(side='left')
        choices=[LEVELS[i][0] for i in VISIBLE_LEVELS]
        self.level=ttk.Combobox(strength,values=choices,state='readonly',width=10)
        self.level.current(VISIBLE_LEVELS.index(saved_level()))
        if PURE:
            self.level.configure(values=['即时'],state='disabled')
            self.level.current(0)
        self.level.pack(side='left',padx=8)
        self.level.bind('<<ComboboxSelected>>',self.change_level)
        self.progress=tk.StringVar(value=self.budget_text())
        tk.Label(strength,textvariable=self.progress,bg=SOFT,fg=MUTED,font=(FONT,9)).pack(side='right')
        self.card_panel=tk.Frame(root,bg=BG,padx=10,pady=7)
        self.card_panel.pack(fill='x')
        heading=tk.Frame(self.card_panel,bg=BG)
        heading.pack(fill='x',pady=(0,4))
        tk.Label(heading,text='记牌器',bg=BG,fg=INK,font=(FONT,10,'bold')).pack(side='left')
        tk.Label(heading,textvariable=self.count,bg=BG,fg=MUTED,font=(FONT,9)).pack(side='right')
        panel=tk.Frame(self.card_panel,bg=BG)
        panel.pack(fill='x')
        self.numbers=[]
        for col,rank in enumerate(LABELS):
            panel.columnconfigure(col,weight=1,uniform='card')
            face=SOFT if col%2==0 else BG
            tk.Label(panel,text=rank,bg=face,fg=WARN if rank=='王' else MUTED,
                     font=(FONT,9,'bold')).grid(row=0,column=col,sticky='ew')
            label=tk.Label(panel,text='–',bg=face,fg=MUTED,font=('Segoe UI',12,'bold'))
            label.grid(row=1,column=col,sticky='ew')
            self.numbers.append(label)
        self.divider=tk.Frame(root,bg=LINE,height=1)
        self.divider.pack(fill='x')
        tools=tk.Frame(root,bg=BG,padx=10,pady=4)
        tools.pack(fill='x')
        self.compact_count=tk.Label(tools,textvariable=self.count,bg=BG,fg=MUTED,font=(FONT,9))
        self.button(tools,'设置',lambda:self.open_tab(3))
        self.more=self.button(tools,'详情',self.expand)
        self.pause=self.button(tools,'暂停',self.toggle)
        self.make_details()
        root.bind('<F8>',lambda e:self.toggle())
        root.bind('<F9>',lambda e:self.expand())
        root.bind('<F10>',lambda e:self.compact())
        root.bind('<F11>',lambda e:self.open_tab(2))
        self.small=False
        self.restoring=True
        self.restore_window()
        self.restoring=False
        self.events.operation('启动助手',f'{APP_TITLE}，{self.level.get()}，{self.model.get()}，'
                              f'置顶 {self.pin.get()}，精简 {self.small}，详情 {self.detail}')
        self.last_connection=None
        self.scan()

    def button(self,where,text,action):
        b=tk.Button(where,text=text,command=action,relief='flat',bd=0,
                    bg=BG,fg=INK if text in self.icons else ACCENT,activebackground=LINE,
                    activeforeground=ACCENT,disabledforeground=MUTED,cursor='hand2',padx=6,pady=5)
        if text in self.icons:
            b.configure(image=self.icons[text],compound='left')
        b.bind('<Enter>',lambda e:b.configure(bg=SOFT))
        b.bind('<Leave>',lambda e:b.configure(bg=BG))
        b.pack(side='right')
        return b

    def result_color(self,*args):
        msg=self.result.get()
        color=(theme.PASS if msg in ('建议过牌','建议不叫') else MUTED if msg=='要不起' else
               WARN if any(t in msg for t in ('核对','遮挡','失败','确认','托管','放大')) else ACCENT)
        title=msg
        if msg=='建议不叫':
            title='建议不叫地主'
        elif msg.startswith('建议叫 '):
            title='建议叫地主 · '+msg[4:]
        elif msg.startswith('出 '):
            move=msg[2:].split()
            if len(move)==1:
                title='出单 '+move[0]
            elif len(move)==2 and move[0]==move[1]:
                title='出对 '+move[0]
            elif len(move)==4 and len(set(move))==1:
                title='炸弹 '+move[0]
        self.headline.set(title)
        size=14 if len(title)>16 else 18
        self.result_label.configure(fg=color,font=(FONT,size,'bold'))

    def clear_table(self):
        self.confirmed_digits=None
        self.context_label.configure(fg=MUTED)
        self.context.set('–')
        for label,side in zip(self.seats,('左家','我','右家')):
            label.configure(text=side+'  –')
        for label in self.numbers:
            label.configure(text='–',fg=MUTED)
        self.count.set('')

    def table_info(self,frame,manual=False):
        (hand,left,right),seat,state=frame
        if seat<0 or not hand or state=='settled':
            self.clear_table()
            if seat<0 and hand and '?' not in hand and state!='settled':
                ranks=cards(hand)
                self.context.set('手牌  '+show(reversed(ranks)).replace(' ',''))
                self.seats[1].configure(text=f'我 · {len(ranks)} 张')
            return
        digits=self.confirmed_digits or (None,None)
        sizes=self.counter.sizes if not manual else None
        for label,i,name in zip(self.seats,(1,0,2),('左','我','右')):
            role='地主' if seat==i else '队友' if i and seat else '农民'
            if not i:
                n=str(len(cards(hand)))
            else:
                read=digits[i-1]
                n=str(read) if read else f'约{sizes[i-1]}' if sizes else '–'
                if self.counter.estimated and read:
                    n+='?'
            label.configure(text=f'{name} · {role}  {n}张' if n!='–' else f'{name} · {role}  –')
        target=left or right
        lead=('左家' if left else '右家')+'出 '+show(cards(target)) if target else '我方领出'
        if state=='wait':
            lead='等待出牌' if not target else lead
        ranks=[show([n]) for n in reversed(cards(hand))]
        text=' '.join(ranks)
        if len(lead)+len(text)>32:
            text=''.join(ranks)
        if len(lead)+len(text)>33:
            text=f'{len(ranks)} 张'
        self.context_label.configure(fg=MUTED)
        self.context.set(lead+'    手牌 '+text)
        if not manual and self.counter.estimated:
            self.count.set('余牌上限')

    def open_tab(self,index):
        if not self.detail:
            self.expand()
        if index==2:
            self.refresh_review()
        self.tabs.select(index)

    def tab_changed(self,event):
        index=self.tabs.index('current')
        if self.detail:
            self.events.operation('切换页面',self.tabs.tab(index,'text'))
        if index==2:
            self.refresh_review()

    def toggle_pin(self):
        self.root.attributes('-topmost',self.pin.get())
        self.events.operation('窗口置顶','开启' if self.pin.get() else '关闭')

    def export_records(self):
        target=filedialog.asksaveasfilename(parent=self.root,title='保存操作记录（含牌局数据）',
            initialfile=datetime.now().strftime('JJAdvisor-操作记录-%Y%m%d-%H%M%S-%f.zip'),
            defaultextension='.zip',filetypes=[('ZIP 压缩包','*.zip')])
        if not target:
            return
        self.events.operation('导出操作记录')
        self.export_button.configure(state='disabled',text='导出中…')
        job=self.replay_pool.submit(export_logs,self.events.directory,target)

        def complete():
            if not job.done():
                self.root.after(100,complete)
                return
            self.export_button.configure(state='normal',text='导出操作记录')
            try:
                job.result()
            except Exception as error:
                self.events.operation('导出失败',type(error).__name__)
                messagebox.showerror('导出失败','请检查日志目录和保存位置的读写权限及剩余空间。',parent=self.root)
                return
            self.events.operation('导出完成','部分记录写入失败' if self.events.record_failed else '')
            if self.events.record_failed:
                messagebox.showwarning('导出完成','部分记录写入失败，压缩包仅包含已保存的记录。',parent=self.root)
            else:
                messagebox.showinfo('导出完成','操作记录、牌局明细和胜率分析已保存到压缩包。',parent=self.root)
        self.root.after(100,complete)

    def compact(self):
        self.small=not self.small
        if not self.restoring:
            self.events.operation('精简界面' if self.small else '完整界面')
        if self.small:
            self.card_panel.pack_forget()
            self.compact_count.pack(side='left')
        else:
            self.compact_count.pack_forget()
            self.card_panel.pack(fill='x',before=self.divider)

    def restore_window(self):
        root=self.root
        self.prefs=SAMPLE_DIR.parent/'window-v75.json'
        try:
            prefs=json.loads(self.prefs.read_text(encoding='utf8'))
            if not isinstance(prefs,dict):
                prefs={}
        except (ValueError,OSError):
            prefs={}
        if prefs.get('model') in self.models[:2]:
            self.model.current(self.models.index(prefs['model']))
            self.switch_model()
        self.pin.set(bool(prefs.get('pin',True)))
        root.attributes('-topmost',self.pin.get())
        if prefs.get('detail'):
            self.expand()
        if prefs.get('compact'):
            self.compact()
        root.update_idletasks()
        xmax=max(0,root.winfo_screenwidth()-root.winfo_reqwidth()-12)
        ymax=max(0,root.winfo_screenheight()-root.winfo_reqheight()-80)
        x,y=prefs.get('x'),prefs.get('y')
        x=min(xmax,max(0,x)) if isinstance(x,int) else max(0,xmax-12)
        y=min(ymax,max(0,y)) if isinstance(y,int) else min(ymax,48)
        root.geometry(f'+{x}+{y}')

    def save_window(self):
        try:
            self.prefs.parent.mkdir(parents=True,exist_ok=True)
            prefs=dict(pin=self.pin.get(),detail=self.detail,compact=self.small,model=str(self.pending_model or jj_recognition.active_model),
                       x=self.root.winfo_x(),y=self.root.winfo_y())
            self.prefs.write_text(json.dumps(prefs),encoding='utf8')
        except (OSError,tk.TclError):
            logging.warning('窗口设置保存失败')

    def confirm_reset(self):
        if self.saved_game or not self.events.pending or messagebox.askyesno(
                '重置本局','清空当前出牌记录并重新识别？',parent=self.root):
            self.events.operation('重置',self.status.get())
            self.reset()
        else:
            self.events.operation('取消重置')

    def set_editable(self,enabled):
        self.role.configure(state='readonly' if enabled else 'disabled')
        self.calculate.configure(state='normal' if enabled else 'disabled')
        for entry in self.entries:
            entry.configure(state='normal' if enabled else 'readonly')

    def isolate(self):
        self.edit()
        if not self.saved_game:
            self.saved_game=(self.session,self.suspended,self.confirmed_seat,self.last_hand)
        self.session=Advisor()
        self.counter=self.session.counter
        self.confirmed_seat=-1
        self.last_hand=''
        self.suspended=None
        self.previous_sizes=None
        self.last_clock=None
        self.snapshot=None
        self.vote=Vote()
        self.clear_table()
        self.render()
        caption='返回实战'
        self.pause.configure(text=caption,image=self.icons[caption])

    def start_trial(self):
        self.events.operation('进入手动试算')
        self.isolate()
        self.offline=False
        self.trial=True
        self.set_editable(True)
        self.result.set('手动试算')
        self.status.set('独立试算')
        self.entries[0].focus_set()

    def make_review(self):
        page=tk.Frame(self.tabs,bg=BG,padx=10,pady=5)
        self.tabs.add(page,text='复盘')
        self.summary=tk.StringVar(value='暂无已完成回合')
        top=tk.Frame(page,bg=BG)
        top.pack(fill='x')
        self.route_stop=Event()
        self.archive=tk.BooleanVar(value=False)
        actions=tk.Frame(page,bg=BG)
        actions.pack(fill='x')
        self.route_button=self.button(actions,'比较路线',self.compare_turn)
        self.outcome_label=tk.Label(actions,text='我方胜负',bg=BG,fg=MUTED,font=(FONT,9),width=18,anchor='w')
        self.outcome_label.pack(side='left')
        self.outcome_box=ttk.Combobox(actions,values=('未标记','胜','负'),state='disabled',width=7)
        self.outcome_box.pack(side='left',padx=6)
        self.outcome_box.bind('<<ComboboxSelected>>',self.mark_outcome)
        self.outcome_id=None
        tk.Checkbutton(top,text='疑难',variable=self.archive,command=self.filter_review,
                       bg=BG,fg=INK,font=(FONT,9)).pack(side='right')
        self.route_button.configure(state='disabled')
        tk.Label(top,textvariable=self.summary,bg=BG,fg=MUTED,font=(FONT,9)).pack(side='left')
        self.rounds=ttk.Treeview(page,columns=('round','model','actual'),show='headings',height=4)
        for k,title in zip(self.rounds['columns'],('轮次','最终建议','实际出牌')):
            self.rounds.heading(k,text=title)
            self.rounds.column(k,width=80,anchor='center')
        self.rounds.tag_configure('diff',foreground=WARN)
        scroll=ttk.Scrollbar(page,orient='vertical',command=self.rounds.yview)
        self.rounds.configure(yscrollcommand=scroll.set)
        self.rounds.pack(fill='x')
        scroll.place(in_=self.rounds,relx=1,anchor='ne',relheight=1)
        self.rounds.bind('<<TreeviewSelect>>',self.review_turn)
        self.recap=tk.Text(page,height=6,width=30,wrap='char',relief='flat',fg=INK,bg=BG,state='disabled')
        detail_scroll=ttk.Scrollbar(page,command=self.recap.yview)
        self.recap.configure(yscrollcommand=detail_scroll.set)
        detail_scroll.pack(side='right',fill='y')
        self.recap.pack(fill='both',expand=True)
        self.tabs.bind('<<NotebookTabChanged>>',self.tab_changed)

    def filter_review(self):
        self.events.operation('复盘筛选','疑难' if self.archive.get() else '常规')
        self.refresh_review()

    def mark_outcome(self,event):
        result=(None,'win','loss')[self.outcome_box.current()]
        if result==self.events.last_result:
            return
        if not self.events.mark_result(self.outcome_id,result):
            self.refresh_review()
            messagebox.showwarning('未保存胜负','请核对复盘局号及日志目录写入权限。',parent=self.root)
        else:
            self.show_outcome()

    def show_outcome(self):
        log=self.events
        self.outcome_box.configure(state='readonly' if self.outcome_id else 'disabled')
        self.outcome_box.set(RESULTS[log.last_result] if self.outcome_id else '–')
        label='我方胜负'
        if self.outcome_id and not log.last_result and log.last_estimate:
            label+=' · 推测'+RESULTS[log.last_estimate]
        self.outcome_label.configure(text=label)

    def refresh_review(self):
        log=self.events
        if not log.review and not log.last_review:
            log.restore_review()
        self.rows=log.cases() if self.archive.get() else list(log.review or log.last_review)
        self.outcome_id=log.last_deal_id if self.rows and not self.archive.get() and not log.review else None
        self.show_outcome()
        stats=log.stats if log.review else log.last_stats
        self.rounds.delete(*self.rounds.get_children())
        if not self.rows:
            self.summary.set('暂无疑难记录' if self.archive.get() else '暂无已完成回合')
            self.route_stop.set()
            self.route_button.configure(state='disabled',text='比较路线')
            self.recap.configure(state='normal')
            self.recap.delete('1.0','end')
            self.recap.configure(state='disabled')
            return
        diff=sum(r['matched'] is False or bool((r.get('analysis') or {}).get('disagreement')) for r in self.rows)
        title='本局' if log.review else '上一局'
        if self.archive.get():
            self.summary.set(f'疑难 {len(self.rows)} 条 · 分歧 {diff}')
        else:
            self.summary.set(f"{title} {len(self.rows)}轮 · 分歧 {diff} · 完成 {stats.get('search',0)} / 中断 {stats.get('cancel',0)}")
        for i in reversed(range(len(self.rows))):
            r=self.rows[i]
            conflict=(r.get('analysis') or {}).get('disagreement')
            flag=r['matched'] is False or conflict or r.get('loss_alternative')
            mark=' · 复盘' if r.get('loss_alternative') else ' · 推演' if conflict else ' · 分歧' if flag else ''
            self.rounds.insert('','end',iid=str(i),tags=('diff',) if flag else (),
                               values=(str(r['turn'])+mark,r['final'] or '–',r['actual'] or '未知'))
        focus=next((i for i,r in enumerate(self.rows) if r.get('auto_replay')),len(self.rows)-1)
        self.rounds.selection_set(str(focus))
        self.rounds.see(str(focus))
        self.review_turn()

    def review_loss(self):
        rows=self.events.last_review
        self.loss_stop.set()
        token=self.loss_stop=Event()
        def replay():
            if SEARCH_PROFILE in ('classic','verified','secure'):
                try:
                    regression_cases.archive(rows,self.events.directory/'loss_cases.jsonl')
                except OSError:
                    logging.exception('保存复盘样本失败')
            return loss_replay.review(rows,token)
        future=self.replay_pool.submit(replay)

        def complete():
            if token.is_set() or self.events.last_review is not rows:
                return
            if not future.done():
                self.root.after(150,complete)
                return
            try:
                result=future.result()
            except Exception:
                logging.exception('自动复盘失败')
                return
            self.events.write('loss_replay',reviewed_deal=self.events.last_deal,estimated=True,**result)
            best=result['best']
            if best:
                for row in rows:
                    if row['turn']==best['turn']:
                        row['auto_replay']=best
                        row['loss_alternative']=best['alternative']
                        break
                if not self.events.review and not self.archive.get() and self.route_stop.is_set():
                    self.refresh_review()
        self.root.after(150,complete)

    def compare_turn(self):
        selection=self.rounds.selection()
        if not selection:
            return
        row=self.rows[int(selection[0])]
        self.events.operation('比较路线',f"{row.get('deal_id') or row.get('origin','')} 第{row['turn']}轮")
        self.route_stop.set()
        token=self.route_stop=Event()
        self.route_button.configure(state='disabled',text='推演中')
        future=self.replay_pool.submit(compare_routes,row,token)
        def complete():
            if token.is_set():
                return
            if not future.done():
                self.root.after(50,complete)
                return
            try:
                row['comparison_paths']=future.result()
            except Exception:
                logging.exception('复盘推演失败')
                row['comparison_paths']=[]
            self.review_turn()
            index=self.recap.search('模拟路线' if row['comparison_paths'] else '本轮无法还原','1.0')
            if index:
                self.recap.yview(index)
        self.root.after(50,complete)

    def review_turn(self,event=None):
        selection=self.rounds.selection()
        if not selection:
            return
        r=self.rows[int(selection[0])]
        if event and self.detail and self.tabs.index('current')==2:
            self.events.operation('查看复盘',f"{r.get('deal_id') or r.get('origin','')} 第{r['turn']}轮，建议 {r['final']}，实出 {r['actual']}")
        self.route_stop.set()
        enabled=(r.get('history') is not None and r.get('used_counts') and all(r['used_counts'])
                 and len(r['scores'])>1 and not r['issue'])
        self.route_button.configure(text='比较路线',state='normal' if enabled else 'disabled')
        hand,left,right=r['cards']
        lines=[f"地主 {('我','左家','右家')[r['seat']]}    手牌 {hand}",
               f"左家 {left or '过'}    右家 {right or '过'}"]
        if r.get('auto_replay'):
            best=r['auto_replay']
            note=' · 分歧较大' if best['gap']<=best['margin'] else ''
            lines.append(f"推测败局 · {best['trials']} 组对照 · 实出 {best['actual']}，可比较 {best['alternative']}（评分差 {best['gap']:+.3f}）{note}")
            for name,route in zip(('实出路线','替代路线'),best['paths']):
                text=tempo.description(route)
                if text:
                    lines.append(text.replace('模拟续打',name+'模拟',1))
        elif r.get('loss_alternative'):
            note=' · 推演未定' if r['analysis'].get('reason')=='uncertain' else ''
            lines.append(f"推测败局 · 可对比 {r['loss_alternative']}{note}")
        if r.get('origin'):
            lines.insert(0,r['origin'])
        if r['positions']:
            lines.append('剩余张数    '+'    '.join(f"{name} {r['sizes'][p]}" for name,p in zip(('我','左','右'),r['positions'])))
        if r['sources']:
            lines.append('头像读数    '+' / '.join(str(n or '–') for n in r['sources']))
        if r.get('repaired'):
            lines.append('断连后核对补记    '+r['repaired'])
        if r['issue']:
            lines.append(r['issue'])
        if r['quick_ms'] is not None:
            lines.append(f"模型首答 {r['quick_ms']} ms")
        if r.get('extra_turns'):
            for right,left,mine in r['extra_turns']:
                lines.append(f"补记   右 {right or '过'}   左 {left or '过'}   我 {mine or '过'}")
        if r['scores']:
            lines.append('模型评分    '+'   '.join(f'{m} {v:+.3f}' for m,v in r['scores']))
        a=r['analysis']
        if a:
            label='中断 · 阶段结果' if a.get('event')=='cancel' else a.get('comparison') or '未完成'
            lines.append(f"后台推演    {label}    {a.get('trials') or 0} 组    {a.get('elapsed_ms') or 0} ms")
            if a.get('disagreement'):
                lines.append(f"模型 {r['quick']}  ·  推演 {a['comparison']}  ·  "+('已采纳' if a.get('adopted') else '保留模型'))
            if a.get('proof_worlds'):
                lines.append(f"残局验证    覆盖 {a['proof_worlds']} 种分牌，首出 {a['closing']}")
            if a.get('forced_control'):
                lines.append('对手报单，已排除必输走法')
            opponents=cooperation.summary(a.get('opponents') or {})
            if opponents:
                lines.append('本局接牌    '+opponents)
            if a.get('criterion')=='partner_handoff':
                lines.append('协同推演    队友接手或收尾的机会更高')
            if a.get('pass_count'):
                lines.append(f"分牌参考了 {a['pass_count']} 次过牌")
            if a.get('tactical'):
                lines.append('送牌或封堵候选    '+a['tactical'])
            if a.get('resnet_move'):
                lines.append('ResNet 建议    '+a['resnet_move'])
            if a.get('continuation') and not r.get('auto_replay'):
                text=tempo.description(a['continuation'])
                if text:
                    lines.append(text)
            if a.get('risks'):
                names={'big_joker':'大王','rocket':'王炸','bomb':'炸弹','last_pair':'最后一对'}
                lines.append('推演中对手持牌占比    '+'   '.join(
                    f'{names[k]} {v:.0%}' for k,v in a['risks'].items() if k in names))
            if a.get('wins'):
                lines.append('获胜分配    '+'   '.join(f"{m} {w}/{a['total']}" for m,w in a['wins']))
            if a.get('means'):
                lines.append('推演评分    '+'   '.join(f'{m} {v:+.3f}' for m,v in a['means']))
        paths=r.get('comparison_paths',None if r.get('auto_replay') else (a or {}).get('routes'))
        if paths:
            lines.append('模拟路线 · 同一组假设分牌，非实际出牌')
            for first,path in paths:
                tags=[tag for tag,key in [('最终建议','final'),('实出','actual')] if first==r[key]]
                lines.append(f"首出 {first}    {' / '.join(tags)}")
                for j in range(0,len(path),3):
                    lines.append('   '.join(name+' '+move for name,move in
                                            zip(('我','右','左'),path[j:j+3])))
        elif 'comparison_paths' in r:
            lines.append('本轮无法还原，请核对记录')
        self.recap.configure(state='normal')
        self.recap.delete('1.0','end')
        self.recap.insert('end',chr(10).join(lines))
        self.recap.yview_moveto(0)
        self.recap.configure(state='disabled')

    def make_details(self):
        self.tabs=ttk.Notebook(self.root)
        self.details=tk.Frame(self.tabs,bg=BG,padx=12,pady=6)
        self.tabs.add(self.details,text='牌局')
        panel=tk.Frame(self.tabs,bg=BG,padx=10,pady=6)
        self.tabs.add(panel,text='模型输入与评分')
        self.report=tk.Text(panel,width=24,height=10,wrap='char',relief='flat',
                            bg=BG,fg=INK,font=(FONT,10),spacing2=2,spacing3=3)
        scroll=ttk.Scrollbar(panel,command=self.report.yview)
        self.report.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        self.report.pack(fill='both',expand=True)
        self.report.tag_configure('head',foreground=ACCENT,font=(FONT,10,'bold'))
        self.report.tag_configure('warn',foreground=WARN)
        self.show_model(None)
        row=tk.Frame(self.details,bg=BG)
        row.pack(fill='x')
        tk.Label(row,text='地主',bg=BG,fg=MUTED).pack(side='left')
        self.role=ttk.Combobox(row,values=('我','左家','右家'),width=6,state='readonly')
        self.role.pack(side='left',padx=8)
        self.role.configure(state='disabled')
        self.button(row,'重置',self.confirm_reset)
        self.button(row,'手动试算',self.start_trial)
        self.entries=[]
        self.button(row,'打开截图',self.open_image)
        self.pin=tk.BooleanVar(value=True)
        tk.Checkbutton(row,text='置顶',bg=BG,variable=self.pin,
            command=self.toggle_pin).pack(side='right')
        for name,var in zip(('手牌','左家','右家'),self.fields):
            line=tk.Frame(self.details,bg=BG)
            line.pack(fill='x',pady=2)
            tk.Label(line,text=name,bg=BG,fg=MUTED).pack(side='left')
            entry=ttk.Entry(line,textvariable=var,font=('Consolas',12))
            entry.pack(side='left',fill='x',expand=True,padx=(8,0))
            entry.configure(state='readonly')
            self.entries.append(entry)
            entry.bind('<Return>',self.manual)
        row=tk.Frame(self.details,bg=BG)
        row.pack(fill='x')
        tk.Label(row,text='T  十    X  小王    D  大王',bg=BG,fg=MUTED,font=(FONT,9)).pack(side='left')
        self.calculate=self.button(row,'计算',self.manual)
        self.calculate.configure(state='disabled')
        tk.Label(self.details,textvariable=self.warning,fg=WARN,bg=BG,anchor='w').pack(fill='x')
        self.log=ttk.Treeview(self.details,columns=('right','left','me'),show='headings',height=4)
        for col,title in [('right','右家出牌'),('left','左家出牌'),('me','我出牌')]:
            self.log.heading(col,text=title)
            self.log.column(col,width=96,minwidth=40,anchor='center')
        self.log.pack(fill='x',pady=4)
        self.log.bind('<<TreeviewSelect>>',self.view_turn)
        self.make_review()
        settings=tk.Frame(self.tabs,bg=BG,padx=10,pady=10)
        self.tabs.add(settings,text='设置')
        row=tk.Frame(settings,bg=BG)
        row.pack(fill='x',pady=6)
        tk.Label(row,text='识牌模型',bg=BG,fg=INK).pack(side='left')
        self.model_note=tk.StringVar()
        tk.Label(row,textvariable=self.model_note,bg=BG,fg=MUTED).pack(side='left',padx=6)
        collection=tk.Frame(settings,bg=BG)
        collection.pack(fill='x',pady=6)
        tk.Label(settings,text='F8 暂停 / 恢复    F9 详情    F10 精简    F11 复盘',bg=BG,fg=MUTED,
                 font=(FONT,9)).pack(anchor='w')
        self.collect_box=tk.Checkbutton(collection,text='本地采集',bg=BG,variable=self.collect,
                                        command=self.collection_changed)
        self.collect_box.pack(side='left')
        self.train_button=self.button(collection,'训练',self.train)
        self.review_button=self.button(collection,'复核',self.review)
        self.model=ttk.Combobox(row,state='readonly',values=('V6 微调','原模型'),width=8)
        self.model.current(0)
        self.model.pack(side='right',padx=4)
        self.model.bind('<<ComboboxSelected>>',self.switch_model)
        self.models=['cards-v6.weights','cards.weights']
        logs=tk.Frame(settings,bg=BG)
        logs.pack(fill='x',pady=6)
        tk.Label(logs,text='本地记录操作和牌局',bg=BG,fg=MUTED).pack(side='left')
        self.export_button=self.button(logs,'导出操作记录',self.export_records)

    def show_model(self,data):
        if data is self.model_snapshot and self.report.cget('state')=='disabled':
            return
        self.model_snapshot=data
        box=self.report
        box.configure(state='normal')
        box.delete('1.0','end')
        def line(value,tag=''):
            box.insert('end',value+'\n',tag)
        if not data:
            line('等待出牌决策')
        else:
            roles=data['positions']
            names={'landlord':'地主','landlord_up':'地主上家','landlord_down':'地主下家'}
            labels=('我','左家','右家')
            for i,p in enumerate(roles):
                side='我方' if i==0 else '队友' if 'landlord' not in (roles[0],p) else '对手'
                line(f"{labels[i]}   {names[p]} · {side}   {data['sizes'][p]} 张",'head' if not i else '')
            if data.get('issue') or not data['reliable']:
                line(data.get('issue') or '记录不全，张数与余牌为估算','warn')
            if data.get('resnet_move'):
                line('ResNet 建议    '+data['resnet_move'],'head')
            elif data.get('resnet_error'):
                line('ResNet 不可用，沿用模型建议','warn')
            if 'check_trials' in data:
                label='复核不足' if data['check_trials']<24 else f"候选净胜 {data['check_net']:+d} 局"
                line(f"换策略复核    {data['check_trials']} 组 · {label}")
            if data.get('proof_worlds'):
                line(f"残局验证    {data['proof_worlds']} 种分牌均可胜 · {data['closing']}",'head')
            if data.get('forced_control'):
                line('对手报单，已排除必输走法','head')
            opponents=cooperation.summary(data.get('opponents') or {})
            if opponents:
                line('本局接牌    '+opponents)
            if data.get('continuation'):
                text=tempo.description(data['continuation'])
                if text:
                    line(text)
            line(MODEL_NAME+' 评分','head')
            for move,value in data.get('scores',[])[:5]:
                line(f'{value:+.4f}    {move}')
            if not data.get('scores'):
                line({'forced':'只有一种合法出法','finish':'可直接出完','partner_finish':'队友可接手走完'}
                     .get(data['reason'],'无可压牌型'))
            if data.get('mode')=='enumerate':
                line(f"分牌覆盖   {data['covered']}/{data['possible']}   合并后 {data['trials']} 组")
            reason={'incomplete':'未遍历完，保留初评','few_samples':'样本不足，保留初评',
                    'uncertain':'评分波动较大，保留初评','small_gain':'优势不足，保留初评',
                    'reply_conflict':'换策略后候选落后，保留初评','improved':'推演与模型有分歧'}.get(data.get('reason'))
            if data.get('disagreement'):
                line('推演有分歧 · '+('采用推演结果' if data.get('adopted') else '保留模型建议'),'head')
            elif reason:
                line(reason,'head')
            if data.get('comparison'):
                line(('推演均分最高   ' if data.get('means') else '残局参考   ')+data['comparison'],'head')
            if data.get('terminal'):
                line('完整分牌模拟 · 获胜分配数','head')
                for move,wins in sorted(data['wins'],key=lambda row:-row[1]):
                    line(f"{wins}/{data['total']}    {move}")
            elif data.get('means'):
                line('推演后评分','head')
                for move,value in sorted(data['means'],key=lambda row:-row[1]):
                    line(f'{value:+.4f}    {move}')
            elif data.get('wins'):
                line('残局获胜分配数','head')
                for move,wins in sorted(data['wins'],key=lambda row:-row[1]):
                    line(f"{wins}/{data['total']}    {move}")
            if data.get('structures'):
                line('出牌后剩余组合（需牌权）','head')
                for move,groups in data['structures'].items():
                    line(f"{move} → {' + '.join(groups)}")
            line('本轮输入','head')
            for label,key in [('手牌','hand'),('目标','target'),('未知牌','unseen'),('底牌','bottom'),('推演锁定','known')]:
                line(f"{label}   {data[key] or '–'}")
            if data.get('bottom_conflict'):
                line('底牌冲突，已忽略','warn')
            line(f"已出炸弹   {data['bombs']}")
            for label,move,last in zip(labels,data['played'],data['last']):
                line(f"{label}已出   {move or '–'}    上次 {last}")
            line('最近动作 · 从早到晚','head')
            line(' / '.join(data['recent']))
        box.configure(state='disabled')
        box.yview_moveto(0)

    def collection_changed(self):
        self.events.operation('本地采集','开启' if self.collect.get() else '关闭')
        self.collector.previous=None
        self.root.title(APP_TITLE+(' · 本地采集中' if self.collect.get() else ''))

    def switch_model(self,event=None):
        self.pending_model=self.models[self.model.current()]
        game=self.saved_game[0] if self.saved_game else self.session
        if game.seat>=0 or self.events.pending:
            self.model_note.set('下一局生效')
            self.events.operation('预约切换识牌模型',self.model.get())
        else:
            self.activate_model()

    def activate_model(self):
        if self.pending_model:
            jj_recognition.active_model=self.pending_model
            if self.accelerator:
                self.accelerator.submit(warm_recognition,self.pending_model)
            self.pending_model=None
            self.row_cache=jj_recognition.RowCache()
            self.model_note.set('已启用')
            if not self.restoring:
                self.events.operation('启用识牌模型',self.model.get())

    def review(self):
        items=pending(self.collector.directory)
        self.events.operation('打开牌面复核',f'{len(items)} 个样本')
        if not items:
            messagebox.showinfo('牌面复核','暂无待复核样本。开启本地采集后，稳定牌面会自动去重保存。',parent=self.root)
            return
        self.edit()
        Review(self.root,items,self.events.operation)

    def train(self):
        if self.training:
            return
        self.edit()
        self.events.operation('开始训练')
        self.training=self.pool.submit(retrain,self.collector.directory)
        self.pause.configure(state='disabled')
        self.train_button.configure(state='disabled',text='训练中')
        self.review_button.configure(state='disabled')
        self.root.after(200,self.finish_training)

    def finish_training(self):
        if not self.training.done():
            self.root.after(200,self.finish_training)
            return
        self.train_button.configure(state='normal',text='训练')
        self.pause.configure(state='normal')
        self.review_button.configure(state='normal')
        try:
            path,baseline,result,total=self.training.result()
            report=f'验证牌行（含增强）  V6 {baseline}/{total}，新模型 {result}/{total}。'
            if result>baseline:
                self.models=self.models[:2]+[path]
                self.model.configure(values=('V6 微调','原模型','本次训练'))
                self.model.current(2)
                self.switch_model()
                report+=' 下一局启用。' if self.pending_model else ' 本次运行已启用新模型。'
            else:
                report+=' 未超过 V6，当前模型不变。'
            self.events.operation('训练完成',f'{baseline} → {result} / {total}')
            messagebox.showinfo('训练完成',report,parent=self.root)
        except Exception as error:
            self.events.operation('训练未完成',type(error).__name__)
            messagebox.showinfo('训练未完成',str(error),parent=self.root)
        finally:
            self.training=None

    def view_turn(self,event):
        sel=self.log.selection()
        if sel:
            self.warning.set('  /  '.join(self.log.item(sel[0],'values')))
            self.events.operation('查看出牌记录',self.warning.get())

    def expand(self):
        self.detail=not self.detail
        if not self.restoring:
            self.events.operation('展开详情' if self.detail else '收起详情',self.tabs.tab('current','text'))
        if self.detail:
            self.refresh_review()
            self.tabs.pack(fill='x')
        else:
            self.tabs.pack_forget()
        caption='收起' if self.detail else '详情'
        self.more.configure(text=caption,image=self.icons[caption])
        if self.detail:
            self.root.update_idletasks()
            available=self.root.winfo_screenheight()-90
            wanted=self.root.winfo_reqheight()
            if wanted>available:
                self.tabs.configure(height=max(140,self.tabs.winfo_reqheight()-(wanted-available)-40))
                self.root.update_idletasks()
            limit=max(0,available-self.root.winfo_reqheight())
            if self.root.winfo_y()>limit:
                self.root.geometry(f'+{max(0,self.root.winfo_x())}+{limit}')

    def edit(self,event=None):
        self.cancel_search('切换试算或截图')
        self.offline_frame=None
        if self.live:
            self.toggle()

    def selected_level(self):
        return 0 if PURE else VISIBLE_LEVELS[self.level.current()]

    def budget_text(self):
        if PURE:
            return '纯模型 · 无推演'
        return f'最多 {LEVELS[self.selected_level()][1]:g} 秒'

    def shutdown(self,event):
        if event.widget is self.root:
            self.route_stop.set()
            self.loss_stop.set()
            self.save_window()
            self.cancel_search('关闭助手',closing=True)
            self.events.close()
            self.analysis.shutdown(wait=False,cancel_futures=True)
            self.replay_pool.shutdown(wait=False,cancel_futures=True)

    def cancel_search(self,reason='取消推演',*,closing=False):
        self.stop.set()
        if self.search:
            if self.live:
                self.events.write('cancel',reason=reason,frame=self.active_key[0],elapsed_ms=self.search_ms(),
                                  search_snapshot=self.search_trace.copy())
            self.search.cancel()
        self.search=None
        self.active_key=None
        self.final_move=None
        self.completed_report=None
        if not closing:
            self.progress.set(self.budget_text())

    def change_level(self,event=None):
        self.cancel_search('切换强度')
        try:
            LEVEL_FILE.parent.mkdir(parents=True,exist_ok=True)
            LEVEL_FILE.write_text(str(self.selected_level()),encoding='ascii')
        except OSError:
            self.progress.set('仅本次生效')
        self.events.operation('切换思考强度',self.level.get())
        if self.live:
            self.session.previous=None
        elif self.offline and self.offline_frame:
            self.apply(*self.offline_frame)

    def refine(self,frame,bar,remaining,message,seconds=None):
        self.latest_seconds=seconds
        plan=self.session.plan
        level=self.selected_level()
        if frame[2]!='play' or not message.startswith(('出 ','建议过牌')):
            if self.active_key:
                self.cancel_search('当前无需推演')
            else:
                self.progress.set(self.budget_text())
            return message
        key=(frame,bar,remaining,level,self.session.used_bottom)
        # Search results stay locked. Pure decisions may be corrected only
        # after the new observation has passed the same turn checks.
        if self.final_move and self.active_key and self.active_key[0]==frame:
            if not PURE or self.active_key==key:
                return self.final_move
        if not plan or not remaining or not bar:
            if self.active_key:
                self.cancel_search('缺少推演条件')
            if not bar:
                self.progress.set('仅供参考 · 记录不全')
            elif not plan:
                self.progress.set('即时建议')
            else:
                self.progress.set(self.budget_text())
            self.active_key=key
            self.final_move=message
            self.show_model(self.session.decision)
            return message
        if key==self.active_key and self.search and self.search.done():
            self.finish_search()
        reserve=6 if level==4 else 4
        refresh=.5 if level==4 else 0.
        if self.live and seconds is not None and seconds<=reserve:
            if self.final_move and key==self.active_key:
                return self.final_move
            self.cancel_search('倒计时不足')
            self.active_key=key
            self.show_model(self.session.decision)
            self.final_move=message
            self.progress.set('即将超时')
            return message
        # Restart only a pending short fallback, never replace an already shown result.
        recovered=(self.live and key==self.active_key and self.search is not None
                   and self.search_trace.get('clock_missing') and seconds is not None
                   and seconds>=reserve+3 and LEVELS[level][1]>2)
        if key!=self.active_key or recovered:
            elapsed=perf_counter()-self.search_start if recovered else 0.
            self.cancel_search('倒计时恢复' if recovered else '推演输入变化')
            self.active_key=key
            self.stop=Event()
            self.search_start=perf_counter()
            self.shown_trials=0
            self.search_trace=dict(clock_seconds=seconds,clock_missing=self.live and seconds is None,
                                   clock_recovered=recovered)
            # Leave time for the next scan and manual play.
            budget=LEVELS[level][1]
            if self.live:
                budget=min(max(0.,budget-elapsed),seconds-reserve-refresh if seconds is not None else 2.)
                self.events.write('search_start',frame=frame,level=level,budget=budget,
                                  seconds=seconds,quick=message,
                                  workers=getattr(self.workers,'capacity',0),
                                  gpu_ocr=jj_recognition.gpu_ready(jj_recognition.active_model),
                                  gpu_batches=resnet_policy.gpu_batches())
            options={'pool':self.workers} if self.workers else {}
            if SEARCH_PROFILE!='classic':
                options['profile']=SEARCH_PROFILE
            self.search=self.analysis.submit(deepen,plan[0],level,self.stop,self.search_trace,budget,**options)
            self.show_model(None)
            self.progress.set(f'最多 {budget:g} 秒')
            self.root.after(40,self.check_search,self.stop)
        # A player may act on the first visible move. Publish only the locked result.
        return self.final_move or '思考中'

    def check_search(self,token):
        if token is not self.stop or token.is_set() or self.search is None:
            return
        if not self.search.done():
            part=self.search_trace.get('partial')
            if (part and part['trials']>self.shown_trials and self.session.decision
                    and self.session.previous==self.active_key[0]):
                self.shown_trials=part['trials']
                if self.live:
                    self.events.write('search_progress',**part)
            elapsed=self.search_ms()/1000
            self.progress.set(f'{self.shown_trials} 组 · {elapsed:.1f} 秒')
            self.root.after(40,self.check_search,token)
            return
        # For live tables publish only after another successful scan confirms
        # the hand, target and turn. A still screenshot has no following frame.
        if self.offline:
            self.finish_search()

    def search_ms(self):
        return round((perf_counter()-self.search_start)*1000)

    def finish_search(self):
        if self.search is None or not self.search.done() or self.stop.is_set():
            return
        try:
            move,note=self.search.result()
            means=self.search_trace.get('means')
            comparison=display_move(self.search_trace.get('selected') or
                                    (max(means,key=lambda item:item[1])[0] if means else move))
            data=self.search_trace
            reason=data.get('reason')
            different=display_move(move)!=self.session.message
            data['disagreement']=comparison!=self.session.message and reason in (
                'improved','endgame','forced_finish','uncertain','reply_conflict','unverified')
            enough_time=not self.live or timely_search(data,self.latest_seconds,self.search_ms())
            blockers=[name for name,blocked in (
                ('reason',reason not in ('improved','endgame','forced_finish')),
                ('clock',not enough_time),('unreliable',not (self.session.decision or {}).get('reliable')),
                ('bottom_conflict',(self.session.decision or {}).get('bottom_conflict')),
                ('gaps',self.session.gaps),('incomplete',self.session.incomplete),
                ('frame_changed',self.session.previous!=self.active_key[0])) if blocked]
            changed=different and not blockers
            data['adoption_blockers']=blockers if different else []
            data['publish_seconds']=self.latest_seconds
            data['adopted']=changed
            self.final_move=display_move(move) if changed else self.session.message
            self.result.set(self.final_move)
            if self.session.decision:
                self.completed_report=dict(self.session.decision,comparison=comparison,**self.search_trace)
                if different and not changed:
                    self.completed_report.pop('continuation',None)
                self.show_model(self.completed_report)
            status={'few_samples':'样本不足','incomplete':'未算完','reply_conflict':'复核保留初评','unverified':'复核不足，保留初评'}.get(reason,note)
            if data['disagreement'] or '快答' in status or '初评' in status:
                status='推演结束'
            self.progress.set(f'{status} · {self.search_ms()/1000:.1f} 秒')
            if self.live:
                self.events.write('search',frame=self.active_key[0],elapsed_ms=self.search_ms(),
                                  result=self.final_move,comparison=comparison,note=note,**self.search_trace)
        except Exception as error:
            if self.live:
                self.events.write('search_error',error=type(error).__name__,result=self.session.message,
                                  elapsed_ms=self.search_ms(),publish_seconds=self.latest_seconds)
            logging.exception('推演失败')
            self.final_move=self.session.message
            self.result.set(self.final_move)
            self.progress.set('推演失败 · 模型建议')
        self.search=None

    def toggle(self):
        if self.training is not None:
            return
        self.cancel_search('暂停识别')
        if self.live and self.session.last:
            self.hold_table()
        if not self.live and self.saved_game:
            self.session,self.suspended,self.confirmed_seat,self.last_hand=self.saved_game
            self.saved_game=None
            self.counter=self.session.counter
            self.offline=False
            self.offline_frame=None
            self.snapshot=None
            self.previous_sizes=None
            self.resume_candidate=None
            self.render()
            for v in self.fields:
                v.set('')
            self.role.set('')
        self.trial=False
        self.set_editable(False)
        self.clear_table()
        self.live=not self.live
        self.events.operation('恢复识别' if self.live else '暂停识别',self.result.get())
        if self.events.pending:
            self.events.write('resume' if self.live else 'pause')
        self.vote=Vote()
        self.job=None
        caption='暂停' if self.live else '恢复'
        self.pause.configure(text=caption,image=self.icons[caption])
        self.session.previous=None
        self.show_model(None)
        self.status.set('识别中' if self.live else '已暂停')
        self.result.set('识别中' if self.live else '已暂停')

    def manual(self,event=None):
        if not self.trial:
            if event is not None:
                return
            self.start_trial()
        self.cancel_search()
        try:
            if self.role.current()<0:
                raise ValueError('请选择地主')
            hand,left,right=[cards(v.get()) for v in self.fields]
            if len(hand)>(17 if self.role.current()>0 else 20):
                raise ValueError('手牌张数过多')
            trace={}
            move=suggest(hand,left,right,self.role.current(),plan=[],trace=trace,blend=use_blend(MODEL_NAME,self.role.current()),pure=PURE)
            self.show_model(trace)
            self.result.set(move if move in ('不出','要不起') else '出 '+move)
            self.status.set('手动试算')
            normalized=tuple(show(m) for m in (hand,left,right))
            self.table_info((normalized,self.role.current(),'play'),manual=True)
            self.events.operation('手动计算',f'地主 {self.role.get()}，手牌 {normalized[0]}，'
                                  f'左家 {normalized[1]}，右家 {normalized[2]}，建议 {move}')
            self.progress.set('即时建议')
            self.count.set('实时记牌已暂停')
            for n in self.numbers:
                n.configure(text='–',fg=MUTED)
        except ValueError as error:
            self.events.operation('手动计算失败',type(error).__name__)
            self.show_model(None)
            self.result.set(str(error))

    def reset(self,reason='reset'):
        self.cancel_search(reason)
        if not self.saved_game:
            self.events.reset(reason)
            self.activate_model()
        self.offline_frame=None
        self.vote=Vote()
        self.previous_sizes=None
        self.last_clock=None
        self.suspended=None
        self.resume_candidate=None
        self.confirmed_seat=-1
        self.last_hand=''
        self.session.reset()
        self.show_model(None)
        self.job=None
        self.snapshot=None
        self.role.set('')
        for v in self.fields:
            v.set('')
        self.result.set('等待发牌' if self.live else '已暂停')
        self.status.set('自动识别' if self.live else '已暂停')
        self.clear_table()
        self.render()

    def open_image(self):
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('牌局截图','*.jpg *.jpeg *.png *.bmp')])
        if not path:
            return
        self.events.operation('打开截图')
        self.isolate()
        self.trial=False
        self.set_editable(False)
        self.offline=True
        self.reset()
        try:
            image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('图片无法读取')
            image=prepare_table(screenshot_table(image))
            frame,bottom=read_frame(image,read(image))
            sizes=read_seats(image,frame[1])
            self.offline_frame=(frame,None,sizes,None,bottom)
            for _ in range(2):
                self.apply(*self.offline_frame)
            if frame[2]!='settled':
                self.status.set('截图分析')
            self.events.operation('截图分析',f'牌面 {frame[0]}，建议 {self.result.get()}')
        except (ValueError,cv2.error,OSError) as error:
            self.events.operation('截图分析失败',type(error).__name__)
            self.result.set(str(error) if isinstance(error,ValueError) else '图片无法读取')

    def render(self):
        c=self.counter
        counts=c.counts
        if c.estimated:
            self.count.set('余牌上限')
        elif counts:
            self.count.set(f'余牌 {sum(counts)} 张')
        else:
            self.count.set('余牌  –')
        possible=[]
        for rank,label,n in zip(LABELS,self.numbers,counts or [None]*len(LABELS)):
            full=n==(2 if rank=='王' else 4)
            if full and not c.estimated:
                possible.append(rank)
            label.configure(text='–' if n is None else str(n),fg=ACCENT if full else INK if n else MUTED)
        self.warning.set('可能有炸弹   '+'  '.join(possible) if possible else '')
        turns=tuple(tuple(show(m) or '过' for m in t) for t in self.session.history)
        if self.snapshot!=turns:
            self.snapshot=turns
            self.log.delete(*self.log.get_children())
            for turn in reversed(turns):
                self.log.insert('','end',values=turn)

    def hold_table(self):
        # Keep the last committed turn, not an in-flight search or OCR votes.
        if self.session.last and self.suspended is None:
            self.suspended=perf_counter()
            self.session.repair=None
            self.resume_candidate=None
            self.events.write('suspend',seat=self.session.seat,hand=show(self.session.last[0]))
        self.session.cancel_score()
        self.cancel_search('暂失牌桌')
        self.vote=Vote()
        self.previous_sizes=None
        self.last_clock=None
        self.session.trail=ActionTrail()
        self.session.previous=None
        self.show_model(None)
        self.clear_table()

    def resume_table(self,frame,bottom):
        values,seat,state=frame
        hand=values[0]
        if not hand or seat<0 or '?' in ''.join(values):
            self.resume_candidate=None
            return False
        game=self.session
        age=perf_counter()-self.suspended
        bottom_ok=bool(bottom and game.bottom and tuple(cards(bottom))==game.bottom)
        changed=(seat!=game.seat or bool(Counter(cards(hand))-Counter(game.last[0]))
                 or (bottom and game.bottom and not bottom_ok))
        # A single animation frame must not discard the previous deal.
        if changed:
            if self.resume_candidate!=(hand,seat,bottom):
                self.resume_candidate=(hand,seat,bottom)
                return False
            self.reset('different_deal')
        else:
            same_hand=cards(hand)==game.last[0]
            if age>30 or (not bottom_ok and (not same_hand or len(cards(hand))<=3)):
                lost=sorted((Counter(game.last[0])-Counter(cards(hand))).elements())
                legal_moves=(game.decision or {}).get('all_scores',[])
                if (age<=4 and not game.gaps and not game.incomplete and game.last_sizes
                        and lost and show(lost) in dict(legal_moves)
                        and ((state=='wait' and not any(values[1:]) and not any(game.last[1:]))
                             or (PURE and state=='play'))):
                    game.repair=(cards(hand),game.last_sizes,lost)
                    game.repair_start=perf_counter()
                else:
                    game.repair=None
                game.gaps=True
                game.plan=[]
                game.analysis_counts=(None,None)
                game.incomplete=True
                game.issue='断连期间记录待核对'
                game.decision=None
                if PURE:
                    game.message='断连期间记录待核对'
            if tuple(map(cards,values))!=game.last:
                game.between=True
            self.events.write('reconnect',elapsed_ms=round(age*1000),bottom_match=bottom_ok,
                              same_hand=same_hand,uncertain=game.gaps)
        self.suspended=None
        self.resume_candidate=None
        return True

    def verify_return(self,frame,remaining,accepted):
        game=self.session
        (hand,left,right),seat,state=frame
        expected,sizes,lost=game.repair
        if seat!=game.seat or cards(hand)!=expected or perf_counter()-game.repair_start>12:
            game.repair=None
            return
        observed=remaining or (None,None)
        moves=(left,right)
        after=tuple(n-len(cards(m)) for n,m in zip(sizes,moves))
        if any(n and n!=k for n,k in zip(observed,after)):
            game.repair=None
            return
        if state=='wait':
            return
        if state=='play' and not accepted:
            return
        game.repair=None
        # A short missed lead: require independent seat evidence and a
        # matching observed move for any side whose digits are unreadable.
        digits=self.confirmed_digits or (None,None)
        if not any(digits) or not all(n or (m and game.observed[i]=={m})
                                      for i,(n,m) in enumerate(zip(digits,moves))):
            return
        if any(seen-{m} for seen,m in zip(game.observed,moves)):
            return
        # Confirm the entire missed transition, including our own play.
        current=tuple(map(cards,frame[0]))
        rows=[(game.last[2],game.last[1],lost)]
        if not valid_transition(game.last,rows,current):
            return
        check=LocalCounter()
        check.record(seat,game.history+rows,current,after)
        if check.estimated:
            return
        game.gaps=game.incomplete=False
        game.issue=''
        if self.events.pending:
            self.events.pending['context']['repaired']=show(lost)
        self.events.write('history_repaired',move=show(lost),sizes=after,observed=digits)

    def apply(self,frame,bar=None,remaining=None,templates=None,bottom='',seconds=None,settlement_reading=None):
        raw=frame
        values,seat,state=frame
        if self.live and self.vote.transient(frame,perf_counter()):
            self.events.write('hand_pending',frame=frame)
            self.result.set('识别中' if state=='play' else '等待你的回合')
            return
        if self.active_key and self.active_key[0]!=frame:
            # Do not publish through an ambiguous frame. Reuse work only
            # after the exact same turn has been confirmed again.
            if '?' not in ''.join(values) or state!='play' or self.active_key[0][1]!=seat:
                self.cancel_search('牌面变化 · '+state)
        hand=values[0]
        if self.live and self.session.last and state in ('wait','forced','play'):
            if not hand and self.suspended is None:
                self.hold_table()
            if self.suspended is not None and not self.resume_table(frame,bottom):
                self.status.set('保留本局记录')
                self.result.set('等待确认牌桌')
                return
        if state=='settled':
            self.vote=Vote()
            self.suspended=None
            self.resume_candidate=None
            self.previous_sizes=None
        if state.startswith('bid'):
            if self.confirmed_seat>=0 or self.session.seat>=0:
                self.reset('bidding')
            seat=-1
            frame=(hand,'',''),seat,state
            values=frame[0]
            bar=None
        # Carry a confirmed seat through animation only within the same deal.
        if not hand or state.startswith('bid'):
            self.confirmed_seat=-1
            self.last_hand=''
        elif '?' not in hand:
            if Counter(hand)-Counter(self.last_hand):
                self.confirmed_seat=-1
            if seat<0 and self.confirmed_seat>=0:
                seat=self.confirmed_seat
                frame=values,seat,state
            self.last_hand=hand
        clock_read=seconds
        if state!='play':
            self.last_clock=None
        elif seconds is not None:
            self.last_clock=(frame,seconds,perf_counter())
        elif self.last_clock and self.last_clock[0]==frame:
            age=perf_counter()-self.last_clock[2]
            if age<3.0:
                seconds=max(0,int(self.last_clock[1]-age))
        accepted=self.vote.accept(frame)
        log_frame=self.live and self.events.track_deal(hand,seat,state,accepted)
        if self.active_key and self.active_key[0]==frame and self.session.last and not self.session.between:
            self.session.previous=frame
        if accepted:
            self.session.previous=frame
            if seat>=0:
                self.confirmed_seat=seat
        if hand and seat>=0 and state!='settled' and self.session.seat!=seat:
            if self.live and self.session.seat>=0:
                self.events.finish('seat_changed')
                self.events.write('seat_changed',old=self.session.seat,new=seat)
            self.session.reset()
            self.session.seat=seat
        if seat>=0:
            if hand and state!='settled':
                if not self.session.last and not self.session.bottom:
                    revealed=self.session.opening.observe(frame,templates,accepted,perf_counter())
                    if revealed and (not bottom or tuple(cards(bottom))==revealed):
                        self.session.bottom=revealed
                        self.session.bottom_proven=seat==0
                        self.session.observed=[set(),set()]
                        if self.live:
                            self.events.write('opening_bottom',ranks=show(revealed),seat=seat)
                self.session.observe_bottom(bottom)
            self.role.current(seat)
        else:
            self.role.set('')
        for var,value in zip(self.fields,values):
            if var.get()!=value:
                var.set(value)
        bar=None
        if '?' in ''.join(values):
            if self.live:
                self.events.write('unclear',frame=raw,templates=templates,remaining=remaining,
                                  seconds=seconds,visible_bottom=bottom)
            if state=='wait' and seat==self.session.seat and self.session.last:
                self.session.update(frame)
            self.session.previous=None
            self.previous_sizes=None
            self.show_model(None)
            self.status.set('待核对')
            self.result.set('牌面不清，请核对')
            self.render()
            self.clear_table()
            return
        confirmed=None
        if remaining and self.previous_sizes:
            stable=tuple(n if n==old else None for n,old in zip(remaining,self.previous_sizes))
            confirmed=stable if any(stable) else None
        self.confirmed_digits=confirmed
        if self.session.repair:
            self.verify_return(frame,remaining,accepted)
        self.previous_sizes=remaining
        trace={}
        prior_seat=self.session.seat
        started=perf_counter()
        quick=self.session.update(frame,remaining=confirmed,instant=self.live or not PURE,trace=trace,
                                  executor=self.analysis if self.live and PURE else None,
                                  preview_bid=not bottom and self.confirmed_seat<0)
        if self.live:
            trace.update(level=self.selected_level(),profile=SEARCH_PROFILE,clock_used=seconds,
                         model=Path(jj_recognition.active_model).name,
                         gaps=self.session.gaps,incomplete=self.session.incomplete)
        if self.live and 'reason' in trace:
            trace['decision_mode']='assisted'
            if trace['reason']!='inference_pending':
                trace.setdefault('quick_ms',round((perf_counter()-started)*1000))
            trace['history']=[[show(m) for m in turn] for turn in self.session.history]
            trace['used_cards']=[show(m) for m in self.session.last]
            trace['used_counts']=self.session.analysis_counts
            trace['sources']=confirmed
            trace['model_version']=MODEL_NAME
            self.loss_stop.set()
            self.events.begin(trace,quick,seat)
            if self.detail and self.tabs.index('current')==2:
                self.refresh_review()
        elif self.live and state=='wait' and accepted:
            self.events.observe(hand)
            if self.events.pending:
                table=(values[2],values[1],hand)
                if table!=self.events.pending.get('table'):
                    self.events.pending['table']=table
                    self.events.write('table_observed',right=values[2],left=values[1],hand=hand,
                                      observed=confirmed)
        bar,sizes=self.session.analysis_counts or (None,None)
        if state=='wait':
            bar=self.counter.counts if not self.counter.estimated else None
        conflict=self.session.issue.startswith('左右家张数不符') and state=='play'
        if conflict:
            quick='余牌不符，请核对'
        message=self.refine(frame,bar,sizes,quick,seconds)
        if self.final_move and self.model_snapshot is None and self.active_key and self.active_key[0]==frame:
            self.show_model(self.completed_report or self.session.decision)
        elif not self.final_move and self.search is None:
            self.show_model(self.session.decision if state=='play' and quick==self.session.message else None)
        self.result.set(message)
        if log_frame or (self.live and 'reason' in trace):
            self.events.write('decision' if 'reason' in trace else 'frame',frame=raw,seat=seat,
                              templates=templates,accepted=accepted,
                              bar=bar,remaining=remaining,confirmed=bar is not None,
                              confirmed_sizes=confirmed,
                              visible_bottom=bottom,confirmed_bottom=show(self.session.bottom),
                              counter=self.counter.counts,counter_issue=self.counter.issue,
                              progress=self.progress.get(),
                              clock_read=clock_read,quick=quick,result=message,
                              searching=self.search is not None,**trace)
            if (state=='settled' and self.events.deal_id) or (prior_seat>=0 and self.session.seat<0):
                outcome=self.events.reset('settled' if state=='settled' else 'table_lost',settlement_reading)
                if outcome and outcome.get('result')=='loss':
                    self.review_loss()
                self.activate_model()
                self.refresh_review()
        identity=('我方地主','左家地主','右家地主')[seat] if seat>=0 else '身份待定'
        self.status.set(identity if state=='settled' else f'{identity} · 手牌 {len(values[0])} 张')
        if state=='settled':
            self.status.set('F11 查看复盘')
        elif seat>=0 and hand:
            source='已核对' if confirmed and all(confirmed) else '本地推算'
            if confirmed and not all(confirmed):
                source='左已核对' if confirmed[0] else '右已核对'
            if self.counter.estimated or self.session.gaps:
                source='待核对'
            elif PURE and state=='play' and (self.session.decision or {}).get('bottom_conflict'):
                source='底牌冲突'
            elif PURE and state=='play' and not self.session.bottom:
                source='底牌未确认'
            self.status.set(f'第{len(self.session.history)+1}轮 · {source}')
        if state.startswith('bid'):
            self.status.set(('可叫 1–3 分','可叫 2–3 分','仅可叫 3 分')[int(state[-1])-1])
        elif 'bid_preview' in trace:
            self.status.set('待确认可叫分数')
            self.progress.set('已叫到上限就不叫' if trace['bid_preview'] else '等待叫分按钮')
        self.render()
        self.table_info(frame)
        if self.live and state=='play' and seconds is not None and seconds<=5:
            self.context_label.configure(fg=WARN)
            self.context.set(f'剩 {seconds} 秒    '+self.context.get().split('    ')[0])

    def scan(self):
        if self.live and (self.job is None or self.job.done()):
            if self.job is not None:
                frame=bar=remaining=None
                try:
                    frame,bar,image,templates,remaining,bottom,seconds,*reading=self.job.result()
                    self.apply(frame,bar,remaining,templates,bottom,seconds,*reading)
                    if image is not None and self.collect.get():
                        try:
                            if self.collector.observe(image,frame,remaining or self.counter.counts,templates):
                                self.collect_box.configure(text=f'本地采集 {self.collector.count}')
                                if self.collector.count>=250:
                                    self.collect.set(False)
                                    self.collection_changed()
                                    self.collect_box.configure(state='disabled')
                        except (OSError,ValueError,cv2.error):
                            self.collect.set(False)
                            self.collection_changed()
                            self.collect_box.configure(text='采集失败')
                except ValueError as error:
                    if '等待打开' not in str(error):
                        self.events.write('invalid',frame=frame,bar=bar,remaining=remaining,error=str(error))
                    self.hold_table()
                    alert=str(error)
                    if '托管' in alert:
                        alert='托管中，请取消托管'
                    elif '放大游戏窗口' in alert:
                        alert='请放大游戏窗口'
                    self.result.set(alert)
                    self.status.set('未连接' if '等待打开' in str(error) else '待核对')
                    self.render()
                    self.clear_table()
                except Exception as error:
                    self.events.write('scan_error',frame=frame,error=type(error).__name__)
                    self.result.set('读取失败')
                    self.status.set('待核对')
                    self.hold_table()
                    self.render()
                    self.clear_table()
            if self.job is not None:
                connection=self.status.get() if self.status.get() in ('未连接','待核对') else '已连接'
                if connection!=self.last_connection:
                    self.last_connection=connection
                    self.events.operation('牌桌状态',connection)
            if self.training is None:
                self.job=self.pool.submit(scan_window,self.collect.get(),self.row_cache,bool(self.events.deal_id))
            else:
                self.job=None
        self.root.after(40 if self.live else 90,self.scan)


def warm_recognition(model):
    try:
        if model not in jj_recognition._accelerated:
            return jj_recognition.prepare_gpu(model)
    except Exception:
        logging.exception('GPU 识牌不可用，使用 CPU')


def warm_policy(stop):
    try:
        for role in resnet_policy.ORDER:
            if stop.is_set():
                return
            session=fpdou_policy.session(role)
            if PURE:
                session.run(None,{'x':np.zeros((1,69,4,15),dtype=np.float32)})
            else:
                resnet_policy.session(role)
        if not PURE:
            resnet_policy.prepare_gpu(stop)
    except (Exception,SystemExit):
        logging.exception('GPU 推理不可用，保留 CPU 路径')


def main():
    user.SetProcessDPIAware()
    root=tk.Tk()
    app=Window(root)
    app.workers=None if PURE else start_workers()
    app.accelerator=ThreadPoolExecutor(1)
    app.accelerator.submit(warm_policy,app.warm_stop)
    app.accelerator.submit(warm_recognition,jj_recognition.active_model)
    try:
        root.mainloop()
    finally:
        app.warm_stop.set()
        app.accelerator.shutdown(wait=False,cancel_futures=True)
        if app.workers:
            app.workers.shutdown(wait=False,cancel_futures=True)
        app.pool.shutdown(wait=False,cancel_futures=True)


if __name__=='__main__':
    if '--check-ocr' in sys.argv:
        sys.exit(0 if settlement.self_test() else 1)
    if '--check-gpu' in sys.argv:
        with ThreadPoolExecutor(1) as warm:
            warm.submit(warm_policy,Event()).result()
            device=warm.submit(warm_recognition,jj_recognition.active_model).result()
        jj_recognition.yolo_detect(np.zeros((300,1400,3),np.uint8))
        device=device and jj_recognition.gpu_ready(jj_recognition.active_model)
        sys.exit((0 if device else 1)+(0 if len(resnet_policy.gpu_batches())==3 else 2))
    if '--check-search' in sys.argv:
        if BID_POLICY in ('wp','points','guarded') or SEARCH_PROFILE in (
                'combined','points','control','planning','tempo','team','secure'):
            bidding.coefficients()
        # Exercise the packaged Darknet reader as well as the policy models.
        for model in ('cards-v6.weights','cards.weights'):
            jj_recognition.active_model=model
            jj_recognition.yolo_detect(np.zeros((300,1400,3),np.uint8))
        if PURE:
            for seat in range(3):
                plans=[]
                trace={}
                answer=suggest(cards('2AAQQJJ843'),[12],[10],seat,pure=True,plan=plans,trace=trace)
                if plans or answer!=trace['scores'][0][0]:
                    sys.exit(1)
            sys.exit(0)
        plans=[]
        suggest(cards('2AAQQJJ843'),[12],[10],0,
                bar=(0,1,1,3,1,1,1,1,3,3,1,1,1,2),remaining=(10,10),plan=plans,blend=use_blend(MODEL_NAME,0))
        workers=start_workers()
        try:
            report={}
            deepen(plans[0],4,Event(),report,3.,pool=workers,profile=SEARCH_PROFILE)
            if 'resnet_error' in report or (SEARCH_PROFILE in ('combined','points','control','planning','tempo','team','secure') and not report.get('dual_trials')):
                sys.exit(1)
            sys.exit(0 if workers and report.get('trials',0)>=24 and report.get('resnet_move') else 1)
        finally:
            if workers:
                workers.shutdown(cancel_futures=True)
    main()

