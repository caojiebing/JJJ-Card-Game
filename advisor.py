import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from engine import cards, suggest, get_move_type, show, bid_score, HistoryConflict
from vision import capture, read, user, landlord, turn_state
from counter import CardCounter, LABELS, read_bar, read_seats
from jj_recognition import recognize
import jj_recognition
from samples import Collector
from review import Review, pending
from train_jj import retrain


def inspect_table(image=None):
    if image is None:
        image=capture()
    return analyze_table(image,read(image))


def analyze_table(image,templates):
    state=turn_state(image)
    seat=-1 if state.startswith('bid') else landlord(image)
    values=recognize(image,templates,seat)
    if state.startswith('bid'):
        values=values[0],'',''
    return values,seat,state


def screenshot_table(image):
    # A full desktop capture may include the assistant and other windows.
    # Locate the white mini-program title bar and verify the table below it.
    white=(image.min(axis=2)>246).astype(np.uint8)
    boxes=cv2.connectedComponentsWithStats(white)[2][1:].tolist()
    for x,y,w,h,n in sorted(boxes,key=lambda box:-box[2]):
        if w<500 or not .025<h/w<.105 or n<w*h*.75:
            continue
        bottom=y+h+round(w*9/16)
        if bottom>len(image)+3:
            continue
        area=image[y:bottom,x:x+w]
        if read_bar(area) is not None:
            return area
    return image


class Advisor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.seat=-1
        self.history=[]
        self.last=None
        self.last_sizes=None
        self.gaps=False
        self.incomplete=False
        self.observed=[set(),set()]
        self.previous=None
        self.forced_values=None
        self.between=False
        self.message='等待发牌'

    def recover_moves(self,left,right,remaining):
        # A play can disappear before the local buttons light up. Only use a
        # rank sequence actually seen and confirmed by that seat's card loss.
        moves=[left,right]
        if self.last_sizes and remaining:
            for i,move in enumerate(moves):
                lost=self.last_sizes[i]-remaining[i]
                if lost<=0 or len(move)>=lost:
                    continue
                matches=[m for m in self.observed[i] if len(m)==lost and m.startswith(move)]
                if len(matches)==1:
                    moves[i]=matches[0]
        return tuple(moves)

    def update(self, frame, bar=None, remaining=None):
        values,seat,state=frame
        hand,left,right=values
        if state.startswith('bid'):
            if len(hand)!=17 or '?' in hand:
                self.previous=None
                return '等待手牌完整'
            if self.previous!=frame:
                self.previous=frame
                return '识别中'
            score=bid_score(cards(hand),int(state[-1]))
            return f'建议叫 {score} 分' if score else '建议不叫'
        if not hand or seat<0:
            self.previous=None
            if seat<0 and bar is None and (not hand or len(hand)==17):
                self.reset()
            return '等待发牌' if not hand else '等待确认地主'
        if seat!=self.seat:
            self.reset()
            self.seat=seat
        if state=='wait':
            if self.last:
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
            self.between=True
            self.previous=None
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
            values=hand,left,right
        current=tuple(map(cards,values))
        h,l,r=current
        same_counts=not remaining or not self.last_sizes or remaining==self.last_sizes
        if self.last==current and same_counts:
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
        if self.last and self.last[1:]!=(l,r) and (not same_counts or after<before):
            self.between=True
        if self.last:
            _,old_l,old_r=self.last
            if after-before:
                self.history.clear()
                self.gaps=False
            elif self.between:
                played=sorted((before-after).elements())
                if get_move_type(played)['type']!=15:
                    self.history.append((old_r,old_l,played))
                else:
                    self.gaps=True
        self.observed=[set(),set()]
        self.incomplete=False
        if remaining:
            for position,side,visible in ((1,1,l),(2,0,r)):
                recorded=sum(len(turn[side]) for turn in self.history)+len(visible)
                if recorded+remaining[position-1]!=(20 if seat==position else 17):
                    self.incomplete=True
        self.last_sizes=remaining
        self.between=False
        if state=='forced':
            message='要不起'
        else:
            while True:
                try:
                    message=suggest(h,l,r,seat,self.history,bar,remaining)
                    break
                except HistoryConflict:
                    if not self.history:
                        raise
                    self.history.pop(0)
                    self.gaps=True
            if message=='不出':
                message='建议过牌'
            elif message!='要不起':
                message='出 '+message
        self.last=current
        self.message=message
        return message


def scan_window(collect=False):
    image=capture(window_only=True) if collect else capture()
    templates=read(image)
    frame=analyze_table(image,templates)
    bar=read_bar(image)
    return frame,bar,image if collect else None,templates,read_seats(image,frame[1],bar)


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



BG='#FFFFFF'
INK='#142B43'
MUTED='#52677B'
ACCENT='#125CB5'
SOFT='#EBF4FF'
LINE='#E4EBF2'
FONT='Microsoft YaHei UI'


class Window:
    def __init__(self,root):
        self.root=root
        root.title('出牌助手 V6.8')
        root.attributes('-topmost',True)
        root.resizable(False,False)
        root.configure(bg=BG)
        root.option_add('*Font','{Microsoft YaHei UI} 10')
        self.live=True
        self.offline=False
        self.pool=ThreadPoolExecutor(1)
        self.collector=Collector()
        self.vote=Vote()
        self.collect=tk.BooleanVar(value=False)
        self.training=None
        self.job=None
        self.session=Advisor()
        self.confirmed_seat=-1
        self.last_hand=''
        self.previous_bar=None
        self.counter=CardCounter()
        self.snapshot=None
        self.detail=False
        self.fields=[tk.StringVar() for _ in range(3)]
        self.result=tk.StringVar(value='等待发牌')
        self.status=tk.StringVar(value='连接中')
        self.count=tk.StringVar(value='余牌  –')
        self.warning=tk.StringVar()
        self.result_label=tk.Label(root,textvariable=self.result,bg=SOFT,fg=ACCENT,
            font=(FONT,16,'bold'),height=2,width=28,wraplength=int(root.winfo_fpixels('284p')))
        self.result_label.pack(fill='x')
        panel=tk.Frame(root,bg=BG,padx=10,pady=7)
        panel.pack(fill='x')
        self.numbers=[]
        for col,rank in enumerate(LABELS):
            panel.columnconfigure(col,weight=1,uniform='card')
            tk.Label(panel,text=rank,bg=BG,fg=MUTED,font=(FONT,10)).grid(row=0,column=col)
            label=tk.Label(panel,text='–',bg=BG,fg=MUTED,font=(FONT,12,'bold'))
            label.grid(row=1,column=col)
            self.numbers.append(label)
        tk.Frame(root,bg=LINE,height=1).pack(fill='x')
        tools=tk.Frame(root,bg=BG,padx=10,pady=4)
        tools.pack(fill='x')
        for v in (self.status,self.count):
            tk.Label(tools,textvariable=v,bg=BG,fg=MUTED,font=(FONT,9)).pack(side='left',padx=(0,7))
        self.more=self.button(tools,'详情',self.expand)
        self.pause=self.button(tools,'暂停',self.toggle)
        self.make_details()
        root.bind('<F8>',lambda e:self.toggle())
        root.bind('<F9>',lambda e:self.expand())
        root.update_idletasks()
        root.geometry('+%d+48'%max(0,root.winfo_screenwidth()-root.winfo_width()-24))
        self.scan()

    def button(self,where,text,action):
        b=tk.Button(where,text=text,command=action,relief='flat',bd=0,
                    bg=BG,fg=ACCENT,activebackground=SOFT,cursor='hand2',padx=7,pady=4)
        b.pack(side='right')
        return b

    def make_details(self):
        self.details=tk.Frame(self.root,bg=BG,padx=12,pady=6)
        row=tk.Frame(self.details,bg=BG)
        row.pack(fill='x')
        tk.Label(row,text='地主',bg=BG,fg=MUTED).pack(side='left')
        self.role=ttk.Combobox(row,values=('我','左家','右家'),width=6,state='readonly')
        self.role.pack(side='left',padx=8)
        self.role.bind('<<ComboboxSelected>>',self.edit)
        self.button(row,'重置',self.reset)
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
            entry.bind('<FocusIn>',self.edit)
            entry.bind('<Return>',self.manual)
        row=tk.Frame(self.details,bg=BG)
        row.pack(fill='x')
        tk.Label(row,text='T  十    X  小王    D  大王',bg=BG,fg=MUTED,font=(FONT,9)).pack(side='left')
        self.button(row,'试算',self.manual)
        tk.Label(self.details,textvariable=self.warning,fg='#90520A',bg=BG,anchor='w').pack(fill='x')
        self.log=ttk.Treeview(self.details,columns=('right','left','me'),show='headings',height=4)
        for col,title in [('right','右家出牌'),('left','左家出牌'),('me','我出牌')]:
            self.log.heading(col,text=title)
            self.log.column(col,width=96,minwidth=40,anchor='center')
        self.log.pack(fill='x',pady=4)
        self.log.bind('<<TreeviewSelect>>',self.view_turn)
        row=tk.Frame(self.details,bg=BG)
        row.pack(fill='x')
        self.collect_box=tk.Checkbutton(row,text='本地采集',bg=BG,variable=self.collect,
                                        command=self.collection_changed)
        self.collect_box.pack(side='left')
        self.train_button=self.button(row,'训练',self.train)
        self.review_button=self.button(row,'复核',self.review)
        self.model=ttk.Combobox(row,state='readonly',values=('V6 微调','原模型'),width=8)
        self.model.current(0)
        self.model.pack(side='right',padx=4)
        self.model.bind('<<ComboboxSelected>>',self.switch_model)
        self.models=['cards-v6.weights','cards.weights']

    def collection_changed(self):
        self.collector.previous=None
        self.root.title('出牌助手 V6.8 · 本地采集中' if self.collect.get() else '出牌助手 V6.8')

    def switch_model(self,event=None):
        jj_recognition.active_model=self.models[self.model.current()]
        self.reset()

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
                report+=' 本次运行已启用新模型。'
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
            self.details.pack(fill='x')
        else:
            self.details.pack_forget()
        self.more.configure(text='收起' if self.detail else '详情')

    def edit(self,event=None):
        if self.live:
            self.toggle()

    def toggle(self):
        if self.training is not None:
            return
        self.live=not self.live
        self.vote.frames.clear()
        self.job=None
        if self.live and self.offline:
            self.offline=False
            self.reset()
        self.pause.configure(text='暂停' if self.live else '恢复')
        self.session.previous=None
        self.status.set('识别中' if self.live else '已暂停')
        self.result.set('识别中' if self.live else '已暂停')

    def manual(self,event=None):
        self.edit()
        try:
            if self.role.current()<0:
                raise ValueError('请选择地主')
            hand,left,right=[cards(v.get()) for v in self.fields]
            if len(hand)>(17 if self.role.current()>0 else 20):
                raise ValueError('手牌张数过多')
            move=suggest(hand,left,right,self.role.current())
            self.result.set(move if move in ('不出','要不起') else '出 '+move)
            self.status.set('手动试算')
            self.count.set('实时记牌已暂停')
            for n in self.numbers:
                n.configure(text='–',fg=MUTED)
        except ValueError as error:
            self.result.set(str(error))

    def reset(self):
        self.vote.frames.clear()
        self.previous_bar=None
        self.confirmed_seat=-1
        self.last_hand=''
        self.session.reset()
        self.counter.clear()
        self.job=None
        self.snapshot=None
        self.role.set('')
        for v in self.fields:
            v.set('')
        self.result.set('等待发牌' if self.live else '已暂停')
        self.status.set('自动识别' if self.live else '已暂停')
        self.render()

    def open_image(self):
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('牌局截图','*.jpg *.jpeg *.png *.bmp')])
        if not path:
            return
        self.edit()
        self.offline=True
        self.reset()
        try:
            image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('图片无法读取')
            image=screenshot_table(image)
            frame,bar=inspect_table(image),read_bar(image)
            for _ in range(2):
                self.apply(frame,bar)
            self.status.set('截图分析')
        except (ValueError,cv2.error) as error:
            self.result.set(str(error) if isinstance(error,ValueError) else '图片无法读取')

    def render(self):
        c=self.counter
        counts=None if c.unstable and not c.compact else c.counts
        if counts and None in counts:
            self.count.set('仅大牌')
        elif counts:
            prefix='简版 · 估算 ' if c.compact else '估算 ' if c.estimated else '余牌 '
            self.count.set(prefix+str(sum(counts))+' 张')
        else:
            self.count.set('余牌  –')
        possible=[]
        for rank,label,n in zip(LABELS,self.numbers,counts or [None]*len(LABELS)):
            full=n==(2 if rank=='王' else 4)
            if full:
                possible.append(rank)
            label.configure(text='–' if n is None else str(n),fg=ACCENT if full else INK if n else MUTED)
        self.warning.set('可能有炸弹   '+'  '.join(possible) if possible else '')
        turns=tuple(tuple(show(m) or '过' for m in t) for t in self.session.history)
        if self.snapshot!=turns:
            self.snapshot=turns
            self.log.delete(*self.log.get_children())
            for turn in reversed(turns):
                self.log.insert('','end',values=turn)

    def apply(self,frame,bar,remaining=None):
        values,seat,state=frame
        hand=values[0]
        if state.startswith('bid'):
            if self.confirmed_seat>=0 or self.session.seat>=0:
                self.reset()
            seat=-1
            frame=(hand,'',''),seat,state
            values=frame[0]
            bar=None
        # Carry a confirmed seat through animation only within the same deal.
        # The game counter disappears on bidding and settlement.
        if not hand or (bar is None and state=='wait' and seat<0):
            self.confirmed_seat=-1
            self.last_hand=''
        elif bar is not None and '?' not in hand:
            if Counter(hand)-Counter(self.last_hand):
                self.confirmed_seat=-1
            if seat<0 and self.confirmed_seat>=0:
                seat=self.confirmed_seat
                frame=values,seat,state
            self.last_hand=hand
        if self.vote.accept(frame):
            self.session.previous=frame
            if seat>=0 and bar is not None:
                self.confirmed_seat=seat
        if seat>=0 and self.session.seat!=seat:
            self.session.reset()
            self.session.seat=seat
        if seat>=0:
            self.role.current(seat)
        else:
            self.role.set('')
        for var,value in zip(self.fields,values):
            if var.get()!=value:
                var.set(value)
        self.counter.update(frame,bar)
        if '?' in ''.join(values):
            if state=='wait' and seat==self.session.seat and self.session.last:
                self.session.update(frame)
            self.session.previous=None
            self.status.set('待核对')
            self.result.set('牌面不清，请核对')
            self.render()
            return
        observation=(bar,remaining)
        confirmed_bar=bar if observation==self.previous_bar else None
        self.previous_bar=observation
        message=self.session.update(frame,confirmed_bar,remaining if confirmed_bar else None)
        self.result.set(message)
        identity=('我方地主','左家地主','右家地主')[seat] if seat>=0 else '身份待定'
        self.status.set(f'{identity} · 手牌 {len(values[0])} 张')
        if self.session.history or self.session.gaps or self.session.incomplete:
            note='记录不全' if self.session.gaps or self.session.incomplete else '已记'
            self.status.set(f'{identity} · {note} {len(self.session.history)} 轮')
        if state.startswith('bid'):
            self.status.set(('可叫 1–3 分','可叫 2–3 分','仅可叫 3 分')[int(state[-1])-1])
        self.render()

    def scan(self):
        if self.live and (self.job is None or self.job.done()):
            if self.job is not None:
                try:
                    frame,bar,image,templates,remaining=self.job.result()
                    self.apply(frame,bar,remaining)
                    if image is not None and self.collect.get():
                        try:
                            if self.collector.observe(image,frame,bar,templates):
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
                    self.vote.frames.clear()
                    if '等待打开' in str(error):
                        self.reset()
                    self.session.previous=None
                    self.result.set(str(error))
                    self.status.set('未连接' if '等待打开' in str(error) else '待核对')
                    if self.counter.counts:
                        self.counter.estimated=True
                    self.render()
                except Exception:
                    self.vote.frames.clear()
                    self.session.previous=None
                    self.result.set('读取失败')
                    self.status.set('待核对')
                    self.counter.clear()
                    self.render()
            if self.training is None:
                self.job=self.pool.submit(scan_window,self.collect.get())
            else:
                self.job=None
        self.root.after(90,self.scan)


def main():
    user.SetProcessDPIAware()
    root=tk.Tk()
    app=Window(root)
    root.mainloop()
    app.pool.shutdown(wait=False,cancel_futures=True)


if __name__=='__main__':
    main()

