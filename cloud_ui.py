"""Tk controller. Only the UI thread reads or updates widgets."""
from concurrent.futures import Future
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk
import bailian as api


class Cloud:
    def __init__(self,app):
        self.app=app
        self.root=app.root
        self.note=tk.StringVar()
        self.stats=tk.StringVar()
        self.dialog=None
        self.pending=None
        self.active=self.answer=None
        self.generation=0
        self.previous=None
        self.blocked=False
        self.calls=self.tokens=self.billed=0
        self.cost=0.
        self.update_stats()
        try:
            self.config=api.load()
            self.idle()
        except (ValueError,TypeError,KeyError,OSError):
            self.config=api.DEFAULT.copy()
            self.note.set('百炼配置读取失败 · 仅本地')
        self.root.after(60,self.poll)

    def update_stats(self):
        self.stats.set(f'本次启动 {self.calls} 次请求 · {self.tokens} tokens\n'
                       f'已返回用量 {self.billed} 次 · 估算 ¥{self.cost:.5f}')

    def idle(self):
        mode=self.config['mode']
        self.note.set('请检查百炼设置 · 已用本地' if self.blocked else
                      '本地模式' if mode=='本地' else f'{mode} · {self.config["model"]}')

    def cancel(self):
        self.generation+=1
        self.active=self.answer=None
        self.idle()

    def show(self,plan,local):
        if plan is not self.active:
            self.cancel()
            self.active=plan
            self.ready=monotonic()+.22
            self.local=local
            self.sent=plan is self.previous
            if plan and plan.get('reason') and self.config['mode']!='云端':
                self.note.set(plan['reason'])
        self.app.result.set(self.answer or local)

    def launch(self,c,state,choices,test=None):
        future=Future()
        def worker():
            try:
                future.set_result(api.decide(c,state,choices))
            except Exception:
                future.set_result((None,'请求失败',None))
        self.calls+=1
        self.update_stats()
        self.pending=(future,self.generation,monotonic()+c['timeout']/1000,test)
        Thread(target=worker,daemon=True).start()

    def poll(self):
        self.root.after(60,self.poll)
        if self.pending:
            job,generation,end,test=self.pending
            if not job.done():
                if monotonic()>end and not test and generation==self.generation:
                    self.note.set('百炼超时 · 已用本地')
                    self.generation+=1
                return
            self.pending=None
            move,msg,usage=job.result()
            if usage:
                a,b,cost=usage
                self.billed+=1
                self.tokens+=a+b
                self.cost+=cost
                self.update_stats()
            if test:
                if test.winfo_exists():
                    test.configure(text=('连接成功 · ' if move else '连接失败 · ')+msg)
            elif generation==self.generation and self.active:
                if move and monotonic()<=end:
                    if self.config['mode']=='智能':
                        self.answer=self.local
                        note='百炼同意' if move==self.active['ranked'][0] else '百炼备选 '+move
                        self.note.set(note+' · '+msg)
                    else:
                        self.answer='建议过牌' if move=='不出' else '出 '+move
                        self.note.set(self.config['mode']+' · 百炼 '+msg)
                    self.app.result.set(self.answer)
                else:
                    if msg in ('密钥无效','权限不足','模型或地址不可用','请求参数不受支持'):
                        self.blocked=True
                    self.note.set(('超时' if move else msg)+' · 已用本地')
        if self.blocked or not self.active or self.sent or monotonic()<self.ready:
            return
        self.sent=True
        choices=api.options(self.active,self.config['mode'])
        if choices:
            self.previous=self.active
            self.note.set('本地主选 · 百炼复核中' if self.config['mode']=='智能' else '百炼计算中 · 先显示本地')
            self.launch(self.config,self.active['state'],choices)
        elif self.config['mode']=='智能' and not self.active.get('reason'):
            self.note.set('智能 · 本地建议')

    def settings(self):
        if self.dialog and self.dialog.winfo_exists():
            self.dialog.lift()
            return
        w=self.dialog=tk.Toplevel(self.root)
        w.title('百炼设置 · 北京地域')
        w.transient(self.root)
        w.attributes('-topmost',True)
        w.resizable(False,False)
        f=ttk.Frame(w,padding=15)
        f.pack()
        variables={}
        ttk.Label(f,text=api.BASE_URL,foreground='#125CB5').grid(
            row=0,column=0,columnspan=3,sticky='w',pady=(0,8))
        for i,(key,title,values) in enumerate([
            ('key','API Key',None),('mode','出牌模式',api.MODES),
            ('model','百炼模型',tuple(api.RATES)),('timeout','出牌超时（毫秒）',None)],1):
            ttk.Label(f,text=title).grid(row=i,column=0,sticky='w',pady=5)
            v=variables[key]=tk.StringVar(w,value=self.config[key])
            if values:
                field=ttk.Combobox(f,textvariable=v,values=values,state='readonly')
            else:
                field=ttk.Entry(f,textvariable=v,show='*' if key=='key' else '')
            field.grid(row=i,column=1,columnspan=2,sticky='ew',padx=(8,0))
        if not self.config['key']:
            variables['mode'].set('智能')
        ttk.Label(f,text='只需填写 API Key，保存后按所选模式生效。\n'
            '智能模式保留本地主选，关键局面有相近打法时显示百炼备选。\n'
            '双模型仅在相近打法中选择，云端模式可选全部合法动作。\n'
            '联网会向百炼发送手牌、公开牌局记录和选项，按量计费。\n'
            '密钥按 Windows 账户加密。测试使用虚拟牌局，也会计费。\n'
            '连接测试至少等待 10 秒再判超时，不改变出牌时限。',
            foreground='#445977').grid(row=6,column=0,columnspan=3,sticky='w',pady=8)
        ttk.Label(f,textvariable=self.stats).grid(row=7,column=0,columnspan=3,sticky='w')
        status=ttk.Label(f,text='估算按北京标准价，用量以百炼账单为准。',foreground='#125CB5')
        status.grid(row=8,column=0,columnspan=3,sticky='w',pady=8)

        def apply(action):
            c={k:v.get().strip() for k,v in variables.items()}
            try:
                if not c['timeout'].isascii() or not c['timeout'].isdecimal():
                    raise ValueError('超时请填整数')
                c['timeout']=int(c['timeout'])
                if action=='clear':
                    c.update(key='',mode='本地')
                api.validate(c)
                if action=='test':
                    if not c['key']:
                        raise ValueError('请填写 API Key')
                    if self.pending:
                        raise ValueError('上一请求尚未结束')
                    status.configure(text='连接测试中…')
                    c['timeout']=max(10000,c['timeout'])
                    self.launch(c,{'手牌':'3 4 4','需压过':'3','身份':'我方地主'},['4','不出'],status)
                    return
                api.save(c)
            except ValueError as e:
                status.configure(text=str(e))
                return
            except OSError:
                status.configure(text='加密或保存失败，未修改设置')
                return
            self.config=c
            self.blocked=False
            self.previous=None
            if self.active:
                self.app.result.set(self.local)
            self.cancel()
            w.destroy()

        for col,(label,action) in enumerate([('清除密钥','clear'),('测试连接','test'),('保存并启用','save')]):
            ttk.Button(f,text=label,command=lambda a=action:apply(a)).grid(row=9,column=col,padx=3)
        w.update_idletasks()
        w.geometry('+%d+%d'%(max(0,min(self.root.winfo_x(),w.winfo_screenwidth()-w.winfo_width()-16)),
                             max(0,min(self.root.winfo_y(),w.winfo_screenheight()-w.winfo_height()-60))))
