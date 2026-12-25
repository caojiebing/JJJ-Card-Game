import cv2
from pathlib import Path
from tempfile import TemporaryDirectory
import advisor
from unittest.mock import patch
from tkinter import Tk
from engine import cards, suggest
from counter import CardCounter, read_bar

def image(i):
    return cv2.imread('build/table%d.png'%i)

def stable(session, frame):
    session.update(frame)
    return session.update(frame)

for scale in (1,.8,2/3):
    counter=CardCounter()
    for i,total in [(0,34),(1,33),(6,32),(27,31),(33,31),(60,29)]:
        a=cv2.resize(image(i),None,fx=scale,fy=scale)
        bar=read_bar(a)
        assert bar and sum(bar)==total
        for _ in range(3):
            counter.update(advisor.inspect_table(a),bar)
        assert counter.counts==bar and not counter.estimated
    assert counter.counts==(0,1,2,4,3,2,3,1,2,2,2,1,3,3)
    counter.update((('','',''),-1,'wait'))
    assert counter.counts is None
    session=advisor.Advisor()
    # The model ranks passing above spending the 2 against this ace.
    for i,expected in [(0,'等待你的回合'),(6,'建议过牌'),(12,'建议过牌'),(27,'建议过牌'),
                       (30,'等待你的回合'),(33,'出 3 4 5 6 7'),(56,'等待你的回合'),(60,'要不起')]:
        frame=advisor.inspect_table(cv2.resize(image(i),None,fx=scale,fy=scale))
        msg=stable(session,frame)
        print(i,msg)
        assert msg==expected,(frame,msg)
    # No wait frame between 12 and 27. The missing 2 still belongs to us.
    assert session.history==[([7],[14],[17]),([20],[],[30]),([],[],[5,5])]
    assert stable(session,(('34567','',''),1,'play'))=='出 3 4 5 6 7'
    assert not session.history
    assert stable(session,(('44','','33'),2,'play'))=='出 4 4'
    assert session.update((('','',''),-1,'wait'))=='等待发牌'
    assert session.seat==-1
    for seat in [0,1,2]:
        assert suggest(cards('34567'),[],[],seat)=='3 4 5 6 7'

counter=CardCounter()
for hand,left,right,total in [('D2345','A','7',47),('D234','','',47),('D234','A','',46)]:
    for _ in range(5):
        counter.update(((hand,left,right),0,'play'))
    assert counter.estimated and sum(counter.counts)==total


from PIL import ImageGrab
advisor.user.SetProcessDPIAware()
root=Tk()
source=[image(6)]
passed=[]
def check():
    assert app.result.get()=='建议过牌',app.result.get()
    assert app.counter.estimated and '上限' in app.count.get()
    assert sum(int(w.cget('text')) for w in app.numbers)==33
    size=root.winfo_geometry()
    ImageGrab.grab(window=root.winfo_id()).save('build/preview5.png')
    app.more.invoke()
    app.edit()
    app.fields[0].set('34567')
    app.fields[1].set('')
    app.fields[2].set('')
    app.manual()
    assert app.result.get()=='出 3 4 5 6 7'
    with patch.object(advisor.filedialog,'askopenfilename',return_value='build/table6.png'):
        app.open_image()
    assert app.result.get()=='建议过牌' and not app.live,(app.result.get(),app.live)
    root.update_idletasks()
    ImageGrab.grab(window=root.winfo_id()).save('build/details5.png')
    app.more.invoke()
    source[0]=image(0)
    app.pause.invoke()
    def finish():
        assert app.result.get()=='等待你的回合',app.result.get()
        assert size==root.winfo_geometry()
        app.reset()
        assert app.counter.counts is None
        passed.append(True)
        root.destroy()
    root.after(1400,finish)
with TemporaryDirectory() as tmp,patch.object(advisor,'SAMPLE_DIR',Path(tmp)/'samples'), \
        patch.object(advisor,'capture',side_effect=lambda:source[0]):
    app=advisor.Window(root)
    root.after(1800,check)
    root.after(6500,root.destroy)
    root.mainloop()
    app.pool.shutdown()
assert passed
print('UI OK')

