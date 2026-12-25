import sys
from collections import Counter
import cv2
from counter import CardCounter, read_bar
from advisor import inspect_table, Advisor, screenshot_table

def replay(path,rate):
    v=cv2.VideoCapture(path)
    fps=v.get(cv2.CAP_PROP_FPS)
    assert fps>0
    step=max(1,round(fps/rate))
    c=CardCounter()
    s=Advisor()
    previous=None
    counts=Counter()
    import json
    trace=[]
    for i in range(int(v.get(cv2.CAP_PROP_FRAME_COUNT))):
        if not v.grab():
            break
        if i%step:
            continue
        ok,a=v.retrieve()
        assert ok
        if i==0:
            area=screenshot_table(a)
            assert area.shape[1]<a.shape[1]
            # Replay the fixed window in this recording.
            y,x=332,580
        a=a[y:y+855,x:x+1400]
        frame=inspect_table(a)
        bar=read_bar(a)
        c.update(frame,bar)
        msg=s.update(frame)
        trace.append([round(i/fps,2),frame,bar,c.counts,msg])
        key=(frame,bar)
        counts['frames']+=1
        if '?' in ''.join(frame[0]):
            counts['unclear']+=1
        if key!=previous:
            print(round(i/fps,2),*frame,bar,c.counts and (sum(c.counts) if None not in c.counts else '-'),flush=True)
        previous=key
    print(counts,c.counts,s.history)
    with open('build/video61.json','w',encoding='utf8') as f:
        json.dump(trace,f,ensure_ascii=False)
    v.release()

if __name__=='__main__':
    replay(sys.argv[1],float(sys.argv[2]))
