import os

# Workers already run in parallel. Set this before freeze_support and any
# NumPy import so the packaged child processes don't each use every core.
os.environ['OPENBLAS_NUM_THREADS']='1'

if __name__=='__main__':
    from multiprocessing import freeze_support
    freeze_support()

import tkinter as tk
import advisor_theme as theme
import cloud_api
from advisor_theme import BG, INK, MUTED, ACCENT, SOFT, LINE, FONT, WARN
from threading import Event
from time import perf_counter
from pathlib import Path
from decision_log import DecisionLog
import logging
import json
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from engine import cards, suggest, get_move_type, show, bid_score, HistoryConflict, LEVELS, deepen
from engine import compare_routes, start_workers
from endgame import legal
from action_history import ActionTrail, follows, valid_transition
from vision import capture, read, user, landlord, turn_state, bottom_cards, turn_seconds
from counter import LocalCounter, LABELS, read_seats, read_seat_digits
from jj_recognition import recognize
import jj_recognition
from table_image import prepare_table, sidebar_end
from samples import ROOT as SAMPLE_DIR
from samples import Collector
from review import Review, pending
from train_jj import retrain


def inspect_table(image=None):
    if image is None:
        image=capture()
    image=prepare_table(image)
    return analyze_table(image,read(image))


def analyze_table(image,templates,cache=None):
    state=turn_state(image)
    seat=-1 if state.startswith('bid') else landlord(image)
    if state=='settled':
        return ('','',''),seat,state
    values=recognize(image,templates,seat,cache,bidding=state.startswith('bid'))
    return values,seat,state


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


def saved_level():
    try:
        n=int(LEVEL_FILE.read_text(encoding='ascii'))
        if 0<=n<len(LEVELS):
            return n
    except (OSError,ValueError):
        pass
    return 2


def display_move(move):
    if move=='不出':
        return '建议过牌'
    return move if move=='要不起' else '出 '+move


class Advisor:
    def __init__(self):
        self.counter=LocalCounter()
        self.reset()

    def reset(self):
        self.counter.clear()
        self.seat=-1
        self.history=[]
        self.bottom=()
        self.pending_bottom=''
        self.used_bottom=()
        self.decision=None
        self.issue=''
        self.plan=[]
        self.analysis_counts=None
        self.last=None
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
        if not self.bottom and value and value==self.pending_bottom:
            self.bottom=tuple(cards(value))
        self.pending_bottom=value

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

    def update(self, frame, bar=None, remaining=None, *, instant=False, trace=None):
        values,seat,state=frame
        hand,left,right=values
        if state.startswith('bid'):
            if self.seat>=0:
                self.reset()
            if len(hand)!=17 or '?' in hand:
                self.previous=None
                return '等待手牌完整'
            if self.previous!=frame:
                self.previous=frame
                return '识别中'
            try:
                score=bid_score(cards(hand),int(state[-1]))
            except ValueError:
                self.previous=None
                return '请核对叫分手牌'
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
        if self.between:
            left,right=self.recover_moves(left,right,remaining)
            if trace is not None and values[1:]!=(left,right):
                trace['recovered']=(left,right)
            values=hand,left,right
        current=tuple(map(cards,values))
        h,l,r=current
        if current==self.last and not self.between and self.last_observed:
            remaining=tuple(n or old for n,old in zip(remaining or (None,None),self.last_observed))
        same_counts=not remaining or not self.last_sizes or all(
            not n or n==self.last_sizes[i] for i,n in enumerate(remaining))
        recalculating=instant and (self.bottom!=self.used_bottom or (remaining and (not same_counts or (not self.last_sizes and remaining!=self.last_observed))))
        if self.blocked and self.last==current and same_counts:
            return self.message
        self.blocked=False
        if self.last==current and same_counts and not recalculating and not (self.gaps and not self.decision and state=='play'):
            if self.between or self.counter.counts is None:
                self.counter.record(seat,self.history,current,self.last_sizes,self.gaps)
            # A grey button animation may briefly look like a forced pass.
            # Re-evaluate when the playable buttons appear, without logging
            # the same three players twice.
            self.between=False
            if self.forced_values and state=='play':
                self.forced_values=None
            else:
                return self.message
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
                self.gaps=False
            elif self.between and (self.last!=current or not same_counts):
                rows=self.trail.build(self.last,current,self.last_sizes)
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
        elif state=='forced':
            if trace is not None:
                trace['reason']='forced_button'
            message='要不起'
        else:
            try:
                move=suggest(h,l,r,seat,self.history,bar,remaining,
                             plan=self.plan if instant else None,trace=trace,bottom=self.bottom)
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
        self.message=message
        return message


def scan_window(collect=False,cache=None):
    image=prepare_table(capture(window_only=True) if collect else capture())
    if len(image)<745:
        raise ValueError('未定位牌桌，请检查窗口布局')
    templates=read(image)
    frame=analyze_table(image,templates,cache)
    bottom=bottom_cards(image) if frame[1]>=0 else ''
    seconds=turn_seconds(image) if frame[2]=='play' else None
    return frame,None,image if collect else None,templates,read_seat_digits(image,frame[1]),bottom,seconds


class Vote:
    """Confirm the latest full observation. Never synthesize a hand from different turns."""
    def __init__(self):
        self.frames=deque(maxlen=5)

    def accept(self,frame):
        values,seat,state=frame
        if self.frames and self.frames[-1][1:]!=(seat,state):
            self.frames.clear()
        self.frames.append(frame)
        if not values[0] or '?' in ''.join(values) or seat<0:
            return False
        return (len(self.frames)>=2 and self.frames[-2]==frame) or self.frames.count(frame)>=3



def cloud_summary(data):
    if not data.get('cloud_move'):
        return '云端复核 · '+data['cloud_status']
    count=data.get('cloud_trials')
    label=f'单独对比 {count} 组' if count is not None else '已在候选中'
    if data.get('reason')=='cloud_verified':
        label+=' · 已采用' if data.get('adopted') else ' · 未切换'
    return f"云端建议 {data['cloud_move']} · {label} · {data['cloud_status']}"


class Window:
    def __init__(self,root):
        self.root=root
        root.title('出牌助手 V9.0')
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
        self.cloud_pool=ThreadPoolExecutor(2)
        self.cloud_config=self.cloud_job=self.cloud_turn=None
        self.workers=None
        self.replay_pool=ThreadPoolExecutor(1)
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
        choices=[name for name,*_ in LEVELS]
        self.level=ttk.Combobox(strength,values=choices,state='readonly',width=10)
        self.level.current(saved_level())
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
        self.restore_window()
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

    def compact(self):
        self.small=not self.small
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
            self.reset()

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
        self.vote.frames.clear()
        self.clear_table()
        self.render()
        caption='返回实战'
        self.pause.configure(text=caption,image=self.icons[caption])

    def start_trial(self):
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
        self.route_button=self.button(top,'比较路线',self.compare_turn)
        tk.Checkbutton(top,text='疑难',variable=self.archive,command=self.refresh_review,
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
        self.tabs.bind('<<NotebookTabChanged>>',lambda e:self.refresh_review()
                       if self.tabs.index('current')==2 else None)

    def refresh_review(self):
        log=self.events
        if not log.review and not log.last_review:
            log.restore_review()
        self.rows=log.cases() if self.archive.get() else list(log.review or log.last_review)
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
        self.rounds.selection_set(str(len(self.rows)-1))
        self.review_turn()

    def compare_turn(self):
        selection=self.rounds.selection()
        if not selection:
            return
        row=self.rows[int(selection[0])]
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
        self.route_stop.set()
        enabled=(r.get('history') is not None and r.get('used_counts') and all(r['used_counts'])
                 and len(r['scores'])>1 and not r['issue'])
        self.route_button.configure(text='比较路线',state='normal' if enabled else 'disabled')
        hand,left,right=r['cards']
        lines=[f"地主 {('我','左家','右家')[r['seat']]}    手牌 {hand}",
               f"左家 {left or '过'}    右家 {right or '过'}"]
        if r.get('loss_alternative'):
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
            if a.get('cloud_status'):
                lines.append(cloud_summary(a))
            if a.get('disagreement'):
                lines.append(f"模型 {r['quick']}  ·  推演 {a['comparison']}  ·  "+('已采纳' if a.get('adopted') else '保留模型'))
            if a.get('pass_count'):
                lines.append(f"分牌参考了 {a['pass_count']} 次过牌")
            if a.get('tactical'):
                lines.append('送牌或封堵候选    '+a['tactical'])
            if a.get('risks'):
                names={'big_joker':'大王','rocket':'王炸','bomb':'炸弹','last_pair':'最后一对'}
                lines.append('推演中对手持牌占比    '+'   '.join(
                    f'{names[k]} {v:.0%}' for k,v in a['risks'].items() if k in names))
            if a.get('wins'):
                lines.append('获胜分配    '+'   '.join(f"{m} {w}/{a['total']}" for m,w in a['wins']))
            if a.get('means'):
                lines.append('推演评分    '+'   '.join(f'{m} {v:+.3f}' for m,v in a['means']))
        paths=r.get('comparison_paths',(a or {}).get('routes'))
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
            command=lambda:self.root.attributes('-topmost',self.pin.get())).pack(side='right')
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
        self.make_cloud_settings(settings)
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

    def make_cloud_settings(self,parent):
        row=tk.Frame(parent,bg=BG)
        row.pack(fill='x')
        tk.Label(row,text='云端复核',bg=BG,fg=INK).pack(side='left')
        self.cloud_provider=ttk.Combobox(row,state='readonly',width=17,
                                        values=('百炼 · 北京','OpenRouter 免费'))
        self.cloud_provider.current(0)
        self.cloud_provider.pack(side='left',padx=6)
        self.cloud_button=self.button(row,'启用',self.toggle_cloud)
        self.cloud_status=tk.StringVar(value='仅本地 · DouZero WP')
        tk.Label(row,textvariable=self.cloud_status,width=1,anchor='w',bg=BG,fg=MUTED,
                 font=(FONT,9)).pack(side='left',fill='x',expand=True)
        fields=tk.Frame(parent,bg=BG)
        fields.pack(fill='x',pady=3)
        tk.Label(fields,text='API Key',bg=BG,fg=INK).pack(side='left')
        self.key_input=tk.StringVar()
        self.space_input=tk.StringVar()
        self.cloud_key=ttk.Entry(fields,width=10,show='•',exportselection=False,textvariable=self.key_input)
        self.cloud_key.pack(side='left',fill='x',expand=True,padx=6)
        tk.Label(fields,text='空间 ID（选填）',bg=BG,fg=INK).pack(side='left')
        self.cloud_space=ttk.Entry(fields,width=11,textvariable=self.space_input)
        self.cloud_space.pack(side='right')
        self.cloud_provider.bind('<<ComboboxSelected>>',self.cloud_provider_changed)
        test=tk.Frame(parent,bg=BG)
        test.pack(fill='x')
        self.test_button=self.button(test,'测试连接',self.test_connection)
        self.test_note=tk.Label(test,bg=BG,anchor='w',font=(FONT,9),width=1)
        self.test_note.pack(side='left',fill='x',expand=True)
        self.test_job=None
        self.probe_revision=0
        self.reset_probe()
        for var in (self.key_input,self.space_input):
            var.trace_add('write',self.reset_probe)

    def reset_probe(self,*args):
        self.probe_revision+=1
        if not self.cloud_config:
            self.cloud_status.set('仅本地 · DouZero WP')
        self.test_note.configure(text='测试将调用模型一次，可能计费',fg=MUTED)

    def test_connection(self):
        if self.test_job is not None:
            return
        config=self.cloud_config or self.entered_config()
        if not config:
            self.test_note.configure(text=self.cloud_status.get(),fg=WARN)
            return
        revision=self.probe_revision
        self.test_button.configure(state='disabled')
        self.test_note.configure(text='正在验证模型…',fg=MUTED)
        self.test_job=self.cloud_pool.submit(cloud_api.probe,config)
        def poll():
            if not self.test_job.done():
                self.root.after(80,poll)
                return
            job,self.test_job=self.test_job,None
            self.test_button.configure(state='normal')
            if revision!=self.probe_revision:
                return
            try:
                ok,message=job.result()
            except Exception:
                ok,message=False,'测试失败，请稍后重试'
            self.test_note.configure(text=message,fg=theme.PASS if ok else WARN)
        self.root.after(80,poll)

    def cloud_provider_changed(self,event=None):
        self.reset_probe()
        self.cloud_key.delete(0,'end')
        self.cloud_space.configure(state='normal' if self.cloud_provider.current()==0 else 'disabled')
        self.cloud_status.set('仅本地')

    def entered_config(self):
        key=self.cloud_key.get().strip()
        provider=('bailian','free')[self.cloud_provider.current()]
        workspace=self.cloud_space.get().strip() if provider=='bailian' else ''
        if not key or not key.isascii() or not key.isprintable() or ' ' in key:
            self.cloud_status.set('请核对 Key')
            return
        if workspace and (workspace.lower().startswith('sk-') or workspace==key):
            self.cloud_status.set('空间 ID 无效')
            return
        try:
            cloud_api.endpoint(provider,workspace)
        except ValueError:
            self.cloud_status.set('空间 ID 无效')
            return
        return provider,workspace,key

    def toggle_cloud(self):
        if self.cloud_config:
            self.cloud_config=None
            self.cancel_search()
            self.cloud_provider.configure(state='readonly')
            self.cloud_key.configure(state='normal')
            self.cloud_provider_changed()
            self.cloud_button.configure(text='启用')
            self.root.title(self.root.title().removesuffix(' · 云端复核'))
            return
        config=self.entered_config()
        if not config:
            return
        provider=config[0]
        service='百炼北京 Qwen3.5-Flash' if provider=='bailian' else 'OpenRouter 免费路由及其模型提供方'
        if not messagebox.askyesno('启用云端复核',
                f'深度及以上档位会向{service}发送手牌、底牌、出牌记录、座位、余牌张数和合法动作。'
                '不发送截图。百炼可能按量收费。密钥仅本次运行有效。',parent=self.root):
            return
        self.cloud_config=config
        self.cloud_key.delete(0,'end')
        for widget in (self.cloud_provider,self.cloud_space,self.cloud_key):
            widget.configure(state='disabled')
        self.cloud_button.configure(text='关闭')
        self.cloud_status.set('已启用')
        self.root.title(self.root.title()+' · 云端复核')

    def cloud_request(self,plan,budget):
        info,_,_,sizes,_,_=plan
        turn=(self.events.deal,self.events.turn)
        if (not self.cloud_config or not self.live or self.offline or self.trial
                or self.level.current()<2 or budget<1.5 or self.latest_seconds is None
                or not self.session.decision or not self.session.decision.get('reliable')
                or self.session.decision.get('bottom_conflict') or self.session.issue
                or self.session.gaps or self.session.incomplete or self.cloud_turn==turn
                or min(sizes)<=2 or len(info.player_hand_cards)+sum(sizes)<=15
                or (self.cloud_job and not self.cloud_job.done())):
            return None
        self.cloud_turn=turn
        self.cloud_status.set('请求中')
        self.cloud_job=self.cloud_pool.submit(cloud_api.live_choice,self.cloud_config,
                cloud_api.live_data(plan,self.session.used_bottom),self.stop,min(3.,budget-.3))
        return self.cloud_job

    def show_model(self,data):
        if data is self.model_snapshot and self.report.cget('state')=='disabled':
            return
        self.model_snapshot=data
        box=self.report
        offset=box.yview()[0] if data and data.get('preview') else 0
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
            line('模型原始评分','head')
            for move,value in data.get('scores',[])[:5]:
                line(f'{value:+.4f}    {move}')
            if not data.get('scores'):
                line('可直接出完' if data['reason']=='finish' else '无可压牌型')
            if data.get('mode')=='enumerate':
                line(f"分牌覆盖   {data['covered']}/{data['possible']}   合并后 {data['trials']} 组")
            reason={'incomplete':'未遍历完，保留初评','few_samples':'样本不足，保留初评',
                    'uncertain':'评分波动较大，保留初评','small_gain':'优势不足，保留初评',
                    'improved':'推演与模型有分歧'}.get(data.get('reason'))
            if data.get('disagreement'):
                line('推演有分歧 · '+('已更新主建议' if data.get('adopted') else '保留模型建议'),'head')
            elif reason:
                line(reason,'head')
            if data.get('cloud_status'):
                line(cloud_summary(data),'head')
            if data.get('comparison') and data.get('reason')!='cloud_verified':
                line(('推演均分最高   ' if data.get('means') else '残局参考   ')+data['comparison'],'head')
            if data.get('preview'):
                p=data['preview']
                if p['possible']:
                    line(f"遍历中   {p['covered']}/{p['possible']}   暂不排名",'head')
                else:
                    line(f"阶段评分 · {p['trials']} 组 · 仅供参考",'head')
            if data.get('terminal'):
                line('完整分牌模拟 · 获胜分配数','head')
                for move,wins in sorted(data['wins'],key=lambda row:-row[1]):
                    line(f"{wins}/{data['total']}    {move}")
            elif data.get('means'):
                if not data.get('preview'):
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
        box.yview_moveto(offset)

    def collection_changed(self):
        self.collector.previous=None
        self.root.title('出牌助手 V9.0'+(' · 本地采集中' if self.collect.get() else '')+
                        (' · 云端复核' if self.cloud_config else ''))

    def switch_model(self,event=None):
        self.pending_model=self.models[self.model.current()]
        game=self.saved_game[0] if self.saved_game else self.session
        if game.seat>=0 or self.events.pending:
            self.model_note.set('下一局生效')
        else:
            self.activate_model()

    def activate_model(self):
        if self.pending_model:
            jj_recognition.active_model=self.pending_model
            self.pending_model=None
            self.row_cache=jj_recognition.RowCache()
            self.model_note.set('已启用')

    def review(self):
        items=pending(self.collector.directory)
        if not items:
            messagebox.showinfo('牌面复核','暂无待复核样本。开启本地采集后，稳定牌面会自动去重保存。',parent=self.root)
            return
        self.edit()
        Review(self.root,items)

    def train(self):
        if self.training:
            return
        self.edit()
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
            messagebox.showinfo('训练完成',report,parent=self.root)
        except Exception as error:
            messagebox.showinfo('训练未完成',str(error),parent=self.root)
        finally:
            self.training=None

    def view_turn(self,event):
        sel=self.log.selection()
        if sel:
            self.warning.set('  /  '.join(self.log.item(sel[0],'values')))

    def expand(self):
        self.detail=not self.detail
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
        self.cancel_search()
        self.offline_frame=None
        if self.live:
            self.toggle()

    def budget_text(self):
        seconds=LEVELS[self.level.current()][1]
        return f'最多 {seconds:g} 秒' if seconds else '仅快答'

    def shutdown(self,event):
        if event.widget is self.root:
            self.route_stop.set()
            self.save_window()
            self.events.close()
            self.stop.set()
            self.analysis.shutdown(wait=False,cancel_futures=True)
            self.cloud_config=None
            self.cloud_pool.shutdown(wait=False,cancel_futures=True)
            self.replay_pool.shutdown(wait=False,cancel_futures=True)

    def cancel_search(self):
        self.stop.set()
        if self.cloud_config and self.cloud_status.get()=='请求中':
            self.cloud_status.set('已启用')
        if self.search:
            if self.live:
                self.events.write('cancel',frame=self.active_key[0],elapsed_ms=self.search_ms(),
                                  search_snapshot=self.search_trace.copy())
            self.search.cancel()
        self.search=None
        self.active_key=None
        self.final_move=None
        self.completed_report=None
        self.progress.set(self.budget_text())

    def change_level(self,event=None):
        self.cancel_search()
        try:
            LEVEL_FILE.parent.mkdir(parents=True,exist_ok=True)
            LEVEL_FILE.write_text(str(self.level.current()),encoding='ascii')
        except OSError:
            self.progress.set('仅本次生效')
        if self.live:
            self.session.previous=None
        elif self.offline and self.offline_frame:
            self.apply(*self.offline_frame)

    def refine(self,frame,bar,remaining,message,seconds=None):
        self.latest_seconds=seconds
        plan=self.session.plan
        level=self.level.current()
        if frame[2]!='play' or not message.startswith(('出 ','建议过牌')):
            if self.active_key:
                self.cancel_search()
            else:
                self.progress.set(self.budget_text())
            return message
        if not level or not plan or not remaining or not bar:
            if self.active_key:
                self.cancel_search()
            if not bar:
                self.progress.set('仅供参考 · 记录不全')
            elif not plan:
                self.progress.set('即时建议')
            else:
                self.progress.set(self.budget_text())
            return message
        key=(frame,bar,remaining,level,self.session.used_bottom)
        if key==self.active_key and self.search and self.search.done():
            self.finish_search()
        reserve=6 if level==4 else 4
        refresh=.5 if level==4 else 0.
        if self.live and seconds is not None and seconds<=reserve:
            if self.final_move and key==self.active_key:
                return self.final_move
            self.cancel_search()
            self.active_key=key
            self.show_model(self.session.decision)
            self.final_move=message
            self.progress.set('快答 · 即将超时')
            return message
        # Restart only a pending short fallback, never replace an already shown result.
        recovered=(self.live and key==self.active_key and self.search is not None
                   and self.search_trace.get('clock_missing') and seconds is not None
                   and seconds>=reserve+3 and LEVELS[level][1]>2)
        if key!=self.active_key or recovered:
            elapsed=perf_counter()-self.search_start if recovered else 0.
            self.cancel_search()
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
                                  seconds=seconds,quick=message)
            options={'pool':self.workers} if self.workers else {}
            cloud=self.cloud_request(plan[0],budget)
            if cloud is not None:
                options['cloud']=cloud
                self.search_trace['cloud_status']='未及时返回'
            self.search=self.analysis.submit(deepen,plan[0],level,self.stop,self.search_trace,budget,**options)
            self.progress.set(f'初评 · 最多 {budget:g} 秒')
            self.root.after(40,self.check_search,self.stop)
        return self.final_move or message

    def check_search(self,token):
        if token is not self.stop or token.is_set() or self.search is None:
            return
        if not self.search.done():
            part=self.search_trace.get('partial')
            if (part and part['trials']>self.shown_trials and self.session.decision
                    and self.session.previous==self.active_key[0] and self.model_snapshot):
                self.shown_trials=part['trials']

                self.show_model(dict(self.session.decision,preview=part,means=part['means']))
                if self.live:
                    self.events.write('search_progress',**part)
            elapsed=self.search_ms()/1000
            self.progress.set(f'初评 · {self.shown_trials} 组 · {elapsed:.1f} 秒')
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
            comparison=display_move(max(means,key=lambda item:item[1])[0] if means else move)
            data=self.search_trace
            reason=data.get('reason')
            if reason=='cloud_verified':
                comparison=display_move(move)
            if self.cloud_config and data.get('cloud_status'):
                self.cloud_status.set('已复核' if data.get('cloud_move') else data['cloud_status'])
            different=display_move(move)!=self.session.message
            data['disagreement']=comparison!=self.session.message and reason in (
                'improved','endgame','forced_finish','uncertain','cloud_verified')
            enough_time=not self.live or (self.latest_seconds is not None and self.latest_seconds>=4)
            changed=bool(different and reason in ('improved','endgame','forced_finish','cloud_verified') and enough_time and
                         self.session.decision and self.session.decision.get('reliable') and
                         not self.session.gaps and not self.session.incomplete and
                         self.session.previous==self.active_key[0])
            data['adopted']=changed
            self.final_move=display_move(move) if changed else self.session.message
            self.result.set(self.final_move)
            if self.session.decision:
                self.completed_report=dict(self.session.decision,comparison=comparison,**self.search_trace)
                self.show_model(self.completed_report)
            status='推演已更新' if changed else '推演有分歧' if data['disagreement'] else note
            if reason=='few_samples':
                status='样本不足 · 用初评'
            self.progress.set(f'{status} · {self.search_ms()/1000:.1f} 秒')
            if self.live:
                self.events.write('search',frame=self.active_key[0],elapsed_ms=self.search_ms(),
                                  result=self.final_move,comparison=comparison,note=note,**self.search_trace)
        except Exception as error:
            if self.live:
                self.events.write('search_error',error=type(error).__name__,result=self.session.message)
            logging.exception('推演失败')
            self.final_move=self.session.message
            self.result.set(self.final_move)
            self.progress.set('推演失败 · 模型建议')
        self.search=None

    def toggle(self):
        if self.training is not None:
            return
        self.cancel_search()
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
        if self.events.pending:
            self.events.write('resume' if self.live else 'pause')
        self.vote.frames.clear()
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
            move=suggest(hand,left,right,self.role.current(),plan=[],trace=trace)
            self.show_model(trace)
            self.result.set(move if move in ('不出','要不起') else '出 '+move)
            self.status.set('手动试算')
            normalized=tuple(show(m) for m in (hand,left,right))
            self.table_info((normalized,self.role.current(),'play'),manual=True)
            self.progress.set('即时建议')
            self.count.set('实时记牌已暂停')
            for n in self.numbers:
                n.configure(text='–',fg=MUTED)
        except ValueError as error:
            self.show_model(None)
            self.result.set(str(error))

    def reset(self,reason='reset'):
        self.cancel_search()
        if not self.saved_game:
            self.events.reset(reason)
            self.activate_model()
        self.offline_frame=None
        self.vote.frames.clear()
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
            frame=analyze_table(image,read(image))
            sizes=read_seats(image,frame[1])
            self.offline_frame=(frame,None,sizes,None,bottom_cards(image))
            for _ in range(2):
                self.apply(*self.offline_frame)
            if frame[2]!='settled':
                self.status.set('截图分析')
        except (ValueError,cv2.error) as error:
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
        self.cancel_search()
        self.vote.frames.clear()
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
                        and state=='wait' and lost and show(lost) in dict(legal_moves)
                        and not any(values[1:]) and not any(game.last[1:])):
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
        # Reject an impossible sequence even if the counts happen to agree.
        target=lost
        for move in (right,left):
            if move:
                ranks=tuple(cards(move))
                if ranks not in legal(ranks,tuple(target)):
                    return
                target=ranks
        check=LocalCounter()
        current=tuple(map(cards,frame[0]))
        check.record(seat,game.history+[(game.last[2],game.last[1],lost)],current,after)
        if check.estimated:
            return
        game.gaps=game.incomplete=False
        game.issue=''
        if self.events.pending:
            self.events.pending['context']['repaired']=show(lost)
        self.events.write('history_repaired',move=show(lost),sizes=after,observed=digits)

    def apply(self,frame,bar=None,remaining=None,templates=None,bottom='',seconds=None):
        raw=frame
        values,seat,state=frame
        if self.active_key and self.active_key[0]!=frame:
            # Do not publish through an ambiguous frame. Reuse work only
            # after the exact same turn has been confirmed again.
            if '?' not in ''.join(values) or state!='play' or self.active_key[0][1]!=seat:
                self.cancel_search()
        hand=values[0]
        if self.live and self.session.last and state in ('wait','forced','play'):
            if not hand and self.suspended is None:
                self.hold_table()
            if self.suspended is not None and not self.resume_table(frame,bottom):
                self.status.set('保留本局记录')
                self.result.set('等待确认牌桌')
                return
        if state=='settled':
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
        quick=self.session.update(frame,remaining=confirmed,instant=True,trace=trace)
        if self.live and 'reason' in trace:
            trace['decision_mode']='assisted' if self.level.current() else 'model'
            trace['quick_ms']=round((perf_counter()-started)*1000)
            trace['history']=[[show(m) for m in turn] for turn in self.session.history]
            trace['used_cards']=[show(m) for m in self.session.last]
            trace['used_counts']=self.session.analysis_counts
            trace['sources']=confirmed
            trace['model_version']='DouZero WP'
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
        elif not self.final_move and not (self.search and self.model_snapshot and self.model_snapshot.get('preview')):
            self.show_model(self.session.decision if state=='play' and quick==self.session.message else None)
        self.result.set(message)
        if self.live:
            self.events.write('decision' if 'reason' in trace else 'frame',frame=raw,seat=seat,
                              model=Path(jj_recognition.active_model).name,templates=templates,accepted=accepted,
                              bar=bar,remaining=remaining,confirmed=bar is not None,
                              confirmed_sizes=confirmed,
                              visible_bottom=bottom,confirmed_bottom=show(self.session.bottom),
                              counter=self.counter.counts,counter_issue=self.counter.issue,
                              progress=self.progress.get(),
                              gaps=self.session.gaps,incomplete=self.session.incomplete,
                              clock_read=clock_read,clock_used=seconds,
                              level=self.level.current(),quick=quick,result=message,
                              searching=self.search is not None,**trace)
            if prior_seat>=0 and self.session.seat<0:
                self.events.reset('settled' if state=='settled' else 'table_lost')
                self.activate_model()
                self.refresh_review()
        self.finish_search()
        identity=('我方地主','左家地主','右家地主')[seat] if seat>=0 else '身份待定'
        self.status.set(identity if state=='settled' else f'{identity} · 手牌 {len(values[0])} 张')
        if state=='settled':
            self.status.set('F11 查看复盘')
        elif seat>=0 and hand:
            source='已核对' if confirmed and all(confirmed) else '本地推算'
            if confirmed and not all(confirmed):
                source='左已核对' if confirmed[0] else '右已核对'
            if self.counter.estimated:
                source='待核对'
            self.status.set(f'第{len(self.session.history)+1}轮 · {source}')
        if state.startswith('bid'):
            self.status.set(('可叫 1–3 分','可叫 2–3 分','仅可叫 3 分')[int(state[-1])-1])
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
                    frame,bar,image,templates,remaining,bottom,seconds=self.job.result()
                    self.apply(frame,bar,remaining,templates,bottom,seconds)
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
            if self.training is None:
                self.job=self.pool.submit(scan_window,self.collect.get(),self.row_cache)
            else:
                self.job=None
        self.root.after(40 if self.live else 90,self.scan)


def main():
    user.SetProcessDPIAware()
    root=tk.Tk()
    app=Window(root)
    app.workers=start_workers()
    try:
        root.mainloop()
    finally:
        if app.workers:
            app.workers.shutdown(wait=False,cancel_futures=True)
        app.pool.shutdown(wait=False,cancel_futures=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--check-search']:
        plans=[]
        suggest(cards('2AAQQJJ843'),[12],[10],0,
                bar=(0,1,1,3,1,1,1,1,3,3,1,1,1,2),remaining=(10,10),plan=plans)
        workers=start_workers()
        try:
            report={}
            deepen(plans[0],4,Event(),report,3.,pool=workers)
            sys.exit(0 if workers and report.get('trials',0)>=24 else 1)
        finally:
            if workers:
                workers.shutdown(cancel_futures=True)
    if sys.argv[1:]==['--check-bailian']:
        # A dummy token must reach the authentication service without a paid call.
        _,note=cloud_api.probe(('bailian','','invalid'))
        sys.exit(0 if note.startswith('HTTP 401 ') else 1)
    main()

