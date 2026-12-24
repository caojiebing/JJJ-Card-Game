from pathlib import Path
from collections import Counter
import cv2
from advisor import inspect_table
from counter import read_bar
from time import perf_counter

# Manually read from the live JJ capture sequence. No image IDs in application logic.
def expected(i):
    if i in (24,54):
        return 'blocked'
    h=('D2' if i<27 else 'D' if i==27 else '')+'AQJJT9998876'+('555' if i<56 else '5')+'43'
    l='A' if 3<=i<=18 else '22' if i==60 else ''
    r='7' if 1<=i<=18 else 'X' if i in (27,30) else ''
    turn='forced' if i==60 else 'play' if 3<=i<=18 or i==27 or 33<=i<=48 else 'wait'
    return (h,l,r),0,turn

stats=Counter()
for p in Path('build').glob('table[0-9]*.png'):
    i=int(p.stem[5:])
    base=cv2.imread(str(p))
    for scale in [1,2/3,.8,.6,1.25]:
        a=cv2.resize(base,None,fx=scale,fy=scale)
        start=perf_counter()
        try:
            row=inspect_table(a)
        except ValueError as error:
            if '托管' not in str(error):
                raise
            row='blocked'
        stats['seconds']+=perf_counter()-start
        expected_row=expected(i)
        name='blocked' if expected_row=='blocked' else 'table'
        stats[name]+=1
        if row!=expected_row:
            stats['miss']+=1
            print(i,scale,expected_row,row)
        if name=='table':
            counts=read_bar(a)
            expected_counts=(int(i<27),3 if i<60 else 1,3 if i<3 else 2,4,3,2,3,1,2,3 if i<1 else 2,2,1,3,3)
            if counts!=expected_counts:
                print(i,scale,'counter',counts)
                stats['bar_miss']+=1
print(stats)
assert stats['table'] and not stats['miss'] and not stats['bar_miss']

