"""Visual resources for the floating advisor. Generated once at display scale."""
from math import sin
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

BG='#0C1322'
SOFT='#121F33'
LINE='#243650'
INK='#ECF4FF'
MUTED='#A3B6CE'
ACCENT='#57DEFF'
PASS='#60E8B5'
WARN='#FFBF69'
FONT='Microsoft YaHei UI'


def configure(root):
    root.configure(bg=BG)
    root.option_add('*Font','{Microsoft YaHei UI} 10')
    for key,value in dict(foreground=INK,activeForeground=INK,activeBackground=SOFT,
                          selectColor=LINE,disabledForeground=MUTED).items():
        root.option_add('*Checkbutton.'+key,value)
    root.option_add('*TCombobox*Listbox.background',SOFT)
    root.option_add('*TCombobox*Listbox.foreground',INK)
    style=ttk.Style(root)
    style.theme_use('clam')
    style.configure('.',background=BG,foreground=INK,fieldbackground=SOFT,
                    bordercolor=LINE,lightcolor=BG,darkcolor=BG,arrowcolor=ACCENT,
                    selectbackground=LINE,selectforeground=INK,font=(FONT,10))
    style.map('.',background=[('active',LINE)],foreground=[('disabled',MUTED)])
    for name in ('TEntry','TCombobox'):
        style.configure(name,insertcolor=INK,padding=3,lightcolor=SOFT,darkcolor=SOFT)
        style.map(name,fieldbackground=[('readonly',SOFT),('disabled',BG)],
                  foreground=[('disabled',MUTED),('readonly',INK)],
                  bordercolor=[('focus',ACCENT)])
    style.layout('TNotebook.Tab',[('Notebook.padding',{'sticky':'nswe','children':[
        ('Notebook.focus',{'sticky':'nswe','children':[('Notebook.label',{'sticky':'nswe'})]})]})])
    style.configure('TNotebook.Tab',padding=(11,6),foreground=MUTED)
    style.map('TNotebook.Tab',background=[('selected',SOFT),('active',LINE)],
              foreground=[('selected',ACCENT)])
    style.configure('Treeview',rowheight=round(root.winfo_fpixels('18p')))
    style.map('Treeview',background=[('selected',LINE)],foreground=[('selected',ACCENT)])
    style.configure('Treeview.Heading',background=LINE,foreground=INK)
    style.configure('Vertical.TScrollbar',background=LINE,troughcolor=BG)


def wave(width,height):
    # Two fine, fading bundles leave the middle clear for the recommendation.
    image=Image.new('RGB',(width*2,height*2),SOFT)
    draw=ImageDraw.Draw(image)
    w,h=image.size
    for x in range(w//2):
        t=x/(w*.5)
        glow=(1-t)**3
        base=(16,29+int(20*glow),49+int(28*glow))
        for side in (x,w-1-x):
            draw.line((side,0,side,h),fill=base)
        for i in range(16):
            y=int(h*(.54+.22*sin(8*t+i*.13-1.6)+.024*(i-8)))
            for side,color in ((x,(55,209,255)),(w-1-x,(121,135,255))):
                rgb=tuple(int(a+(b-a)*glow*.84) for a,b in zip(base,color))
                draw.line((side,y,side,y+1),fill=rgb)
    return ImageTk.PhotoImage(image.resize((width,height),Image.Resampling.LANCZOS))


def draw_icon(name):
    im=Image.new('RGBA',(96,96))
    pen=ImageDraw.Draw(im)
    color=ACCENT
    def line(*points):
        pen.line(points,fill=color,width=8,joint='curve')
    if name=='brand':
        pen.polygon([(48,3),(84,40),(12,40)],fill=color)
        for x in (29,67):
            pen.ellipse((x-23,27,x+23,73),fill=color)
        pen.polygon([(48,43),(64,90),(32,90)],fill=color)
        pen.polygon([(53,21),(32,51),(47,51),(42,69),(64,41),(49,41)],fill=BG)
    elif name=='暂停':
        for x in (22,56):
            pen.rounded_rectangle((x,14,x+18,82),5,fill=color)
    elif name in ('恢复','返回实战'):
        pen.polygon([(21,10),(85,48),(21,86)],fill=PASS)
    elif name=='设置':
        for x,y in ((31,19),(65,48),(31,77)):
            line(6,y,90,y)
            pen.ellipse((x-12,y-12,x+12,y+12),fill=BG,outline=color,width=7)
    elif name in ('详情','收起'):
        for y in (23,51):
            d=22 if name=='详情' else -22
            line(13,y+11-d//2,48,y+11+d//2,83,y+11-d//2)
    elif name=='强度':
        for i in range(4):
            pen.rounded_rectangle((8+i*22,62-i*16,21+i*22,84),4,fill=color)
    return im


def icon(name,size):
    return ImageTk.PhotoImage(draw_icon(name).resize((size,size),Image.Resampling.LANCZOS))
