"""Run against 20261224_205440.mp4. No API calls, no stored frames."""
import sys
import cv2
import advisor as a
import bailian

video=cv2.VideoCapture(sys.argv[1])
assert video.isOpened()
cases=[
    (86.4,(10,2),None),
    (129.2,(17,17),None),
    (254.8,(15,12),'J A A A'),
    (347.4,(17,17),'3 3'),
    (359.6,(17,13),'不出'),
    (365.6,(15,11),'不出'),
    (616.4,(10,2),None),
    (623.2,(9,2),None),
    (634.8,(9,2),None),
    (647.6,(5,2),'J K K K'),
    (719.6,(17,13),None),
    (732.8,(17,12),'2'),
    (754,(8,12),None),
    (760,(7,12),None),
    (765.6,(7,12),'J J A A A A 2 2'),
    (935,(16,16),None)]
for second,sizes,expected in cases:
    video.set(cv2.CAP_PROP_POS_FRAMES,round(second*20))
    ok,screen=video.read()
    assert ok
    table=screen[198:820,305:1334]
    values,seat,state=a.inspect_table(table)
    bar=a.read_bar(table)
    assert state=='play' and '?' not in ''.join(values),(second,values)
    remaining=a.read_seats(table,seat,bar)
    assert remaining==sizes,(second,remaining)
    plan={}
    action=a.suggest(*map(a.cards,values),seat,bar=bar,remaining=remaining,resnet=True,plan=plan)
    if expected:
        assert action==expected,(second,action)
        assert not bailian.options(plan,'智能'),second
    print(second,action,remaining)
video.release()
print('Video checks OK',len(cases))
