"""Manual correction of samples before any subsequent training."""
import json
import tkinter as tk
from tkinter import ttk
from advisor_theme import BG, INK, SOFT, WARN
from collections import Counter

from PIL import Image, ImageTk
from engine import cards, DECK, get_move_type, EnvCard2RealCard


def pending(directory):
    items=[]
    for path in directory.glob('*.json'):
        try:
            meta=json.loads(path.read_text(encoding='utf8'))
            if not meta.get('reviewed') and not meta.get('ignored') and path.with_suffix('.png').is_file():
                items.append((not meta.get('uncertain'),path))
        except (OSError,ValueError):
            continue
    return [path for _,path in sorted(items)]


def corrected(texts):
    codes=[''.join(v.upper().split()).replace('10','T').replace('大王','D').replace('小王','X')
           for v in texts]
    hand,left,right=map(cards,codes)
    if not 1<=len(hand)<=20 or Counter(hand+left+right)-DECK:
        raise ValueError('请检查张数和重复牌')
    if any(get_move_type(m)['type']==15 for m in (left,right)):
        raise ValueError('请检查左右家牌型')
    if codes[0]!=''.join(EnvCard2RealCard[c] for c in reversed(hand)):
        raise ValueError('手牌请从左到右填写')
    return codes


class Review:
    def __init__(self,parent,items,operation=None):
        self.operation=operation
        self.items=items.copy()
        self.window=tk.Toplevel(parent)
        self.window.transient(parent)
        self.window.resizable(False,False)
        self.window.grab_set()
        self.window.configure(bg=BG,padx=12,pady=12)
        self.picture=tk.Label(self.window,bg=BG)
        self.picture.pack()
        self.fields=[]
        for name in ['手牌','左家','右家']:
            row=tk.Frame(self.window,bg=BG)
            row.pack(fill='x',pady=3)
            tk.Label(row,text=name,bg=BG,fg=INK).pack(side='left')
            var=tk.StringVar()
            self.fields.append(var)
            ttk.Entry(row,textvariable=var,font=('Consolas',13)).pack(side='left',fill='x',expand=True,padx=8)
        row=tk.Frame(self.window,bg=BG)
        row.pack(fill='x',pady=5)
        self.status=tk.Label(row,bg=BG,fg=WARN)
        self.status.pack(side='left')
        for title,action in [('确认标注','train'),('留作验证','validation'),('排除','ignore'),('跳过','skip')]:
            ttk.Button(row,text=title,command=lambda act=action:self.submit(act)).pack(side='right',padx=2)
        self.load()

    def load(self):
        if not self.items:
            self.window.destroy()
            return
        path=self.items[0]
        self.meta=json.loads(path.read_text(encoding='utf8'))
        self.window.title('牌面复核 · 剩余 %d'%len(self.items))
        with Image.open(path.with_suffix('.png')) as image:
            view=Image.new('RGB',(1400,385),SOFT)
            view.paste(image.crop((280,155,1120,320)),(280,0))
            view.paste(image.crop((0,515,1400,716)),(0,180))
            view.thumbnail((min(980,self.window.winfo_screenwidth()-60),400))
            self.photo=ImageTk.PhotoImage(view)
        self.picture.configure(image=self.photo)
        for v,label in zip(self.fields,self.meta['labels']):
            v.set(label)
        self.status.configure(text='T = 10    X = 小王    D = 大王')

    def submit(self,action):
        path=self.items[0]
        try:
            if action!='skip':
                meta=self.meta.copy()
                if action=='ignore':
                    meta['ignored']=True
                else:
                    meta.update(labels=corrected([v.get() for v in self.fields]),
                                reviewed=True,split=action)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
                tmp.replace(path)
        except (OSError,ValueError) as error:
            self.status.configure(text=str(error) if isinstance(error,ValueError) else '无法保存标注')
            return
        if self.operation:
            self.operation('牌面复核',{'train':'确认标注','validation':'留作验证','ignore':'排除','skip':'跳过'}[action])
        self.items.pop(0)
        self.load()

