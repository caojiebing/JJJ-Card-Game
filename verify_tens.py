import sys
import cv2
from advisor import Advisor, inspect_table, screenshot_table
from counter import CardCounter, read_bar
from vision import read

full=cv2.imread(sys.argv[1])
game=screenshot_table(full)
assert game.shape[1]==1400
assert read(game)[0]=='D22AKKQJTT9977655443'
for scale in (1,.6,2/3,.8,1.25):
    a=cv2.resize(game,None,fx=scale,fy=scale)
    frame=inspect_table(a)
    assert frame==(('D22AKKQJTT9977655443','',''),0,'play'),frame
    bar=read_bar(a)
    assert bar==(1,2,3,2,3,3,2,2,4,2,3,2,2,3),bar
    c=CardCounter()
    for _ in range(2):
        c.update((('D22AKJT T997765543'.replace(' ',''),'',''),1,'wait'))
    assert sum(c.counts)==37
    for _ in range(2):
        c.update((('?','',''),0,'play'),bar)
        assert not c.counts or sum(c.counts)==34
    assert c.counts==bar
    session=Advisor()
    for _ in range(2):
        c.update(frame,bar)
        msg=session.update(frame)
    assert c.counts==bar and msg=='出 9 9'
    print(scale,msg,sum(c.counts))
