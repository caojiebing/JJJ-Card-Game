"""Check three visible presets, legacy settings and cancellation on state changes."""
import json
import time
from threading import Event
from tkinter import Tk
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import advisor
from collections import Counter
from engine import DECK,LEVELS,cards,late_pools,suggest,deepen,BAR_RANKS
from endgame import evaluate


def bar(pool):
    a=cards(pool)
    return (sum(r in (20,30) for r in a),)+tuple(a.count(r) for r in BAR_RANKS)


def test_search():
    assert [p[1] for p in LEVELS]==[0,1.3,2.6,4.5,5.4]
    plan=[]
    assert suggest(cards('47TQK2'),[],[],0,bar=bar('345779A'),
                   remaining=(3,4),plan=plan)=='2'
    assert deepen(plan[0],0,Event())[0]=='2'
    assert deepen(plan[0],1,Event())==('K','残局已算完')
    stop=Event()
    stop.set()
    assert evaluate([3,4],[[3],[4]],0,[],[],[(6,7)],1,stop=stop) is None
    for seat in range(3):
        for level in [2,3,4]:
            h=cards('2AAQQJJ843')
            pending=[]
            suggest(h,cards('Q'),cards('T'),seat,bar=bar('KK337788T3456789JQK2'),
                    remaining=(10,10),plan=pending)
            assert pending
            started=time.perf_counter()
            decision,note=deepen(pending[0],level,Event())
            duration=time.perf_counter()-started
            print(seat,level+1,decision,note,round(duration,3),flush=True)
            assert note.startswith('推演') and duration<LEVELS[level][1]+.35
            assert decision=='不出' or cards(decision) in pending[0][0].legal_actions
    assert not late_pools({},None,None,37)


def test_window():
    root=Tk()
    frame=(('D2AAQQJJ843KK5556','Q','T'),2,'play')
    counts=None
    sizes=(16,19)
    def blocked(plan,level,stop,trace=None,seconds=None):
        stop.wait(2)
        return 'A','过期'
    with TemporaryDirectory() as directory,patch.object(advisor,'LEVEL_FILE',Path(directory)/'t'), \
            patch.object(advisor,'SAMPLE_DIR',Path(directory)/'samples'), \
            patch.object(advisor.Window,'scan',lambda self:None):
        app=advisor.Window(root)
        try:
            root.update()
            assert app.level.get()=='深度'
            assert tuple(app.level['values'])==('快速','深度','精算')
            for old,new in enumerate((1,1,2,4,4)):
                advisor.LEVEL_FILE.write_text(str(old),encoding='ascii')
                assert advisor.saved_level()==new
            for index,level in enumerate((1,2,4)):
                app.level.current(index)
                app.level.event_generate('<<ComboboxSelected>>')
                root.update()
                assert advisor.saved_level()==level==app.selected_level()
                assert app.progress.get()==f'最多 {LEVELS[level][1]:g} 秒'
            app.level.set('深度')
            with patch.object(advisor,'deepen',side_effect=blocked):
                for _ in range(3):
                    app.apply(frame,counts,sizes)
                token=app.stop
                assert app.search and not token.is_set()
                app.level.set('精算')
                app.change_level()
                assert advisor.saved_level()==4 and token.is_set()
                app.apply(frame,counts,sizes)
                token2=app.stop
                app.apply((frame[0],2,'wait'),counts,sizes)
                app.check_search(token)
                app.check_search(token2)
                assert token2.is_set() and app.result.get()=='等待你的回合'
            app.reset()
            app.level.set('快速')
            late=(('47TQK2','',''),0,'play')
            # Reconstruct the actual cards removed rather than supplying a screenshot bar.
            played=sorted((DECK-Counter(cards('47TQK2345779A'))).elements())
            app.session.seat=0
            app.session.history=[([played[i]] if i<13 else [],[played[13+i]],[played[27+i]])
                                 for i in range(14)]
            for _ in range(3):
                app.apply(late,None,(3,4))
            if app.search:
                app.search.result(timeout=3)
            app.apply(late,None,(3,4))
            assert app.result.get()=='出 7' and app.progress.get().startswith('残局已算完')
            app.apply(late,None,(3,4))
            assert app.result.get()=='出 7'
            path=Path(directory)/'logs'/'decisions.jsonl'
            rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            assert any(r['event']=='cancel' and r['deal']==1 for r in rows)
            decision=next(r for r in rows if r['deal']==2 and r['event']=='decision')
            assert decision['quick']=='出 7' and decision['scores'][0][0]=='7'
            final=next(r for r in rows if r['event']=='search')
            assert final['result']=='出 7' and final['total']==35
            size=path.stat().st_size
            app.apply(late,None,(3,4))
            assert path.stat().st_size==size
            app.pause.invoke()
            assert app.search is None and app.result.get()=='已暂停'
        finally:
            root.destroy()
            app.pool.shutdown()
            app.analysis.shutdown()
    print('Strength OK')


if __name__=='__main__':
    test_search()
    test_window()
