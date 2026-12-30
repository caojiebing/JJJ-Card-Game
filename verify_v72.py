"""V7.2 input display, allocation constraints, and video checks (optional path)."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import sys
import cv2
import tkinter as tk

import advisor
import resnet_policy
from engine import cards, deepen, suggest
from endgame import evaluate
from vision import bottom_cards, turn_seconds


def test_allocations():
    for seat in (1,2):
        plan=[]
        h=cards('D2AAKQJJT87766533')
        counts=(1,3,2,3,3,2,3,4,3,2,2,3,4,2)
        sizes=(20,17) if seat==1 else (17,20)
        suggest(h,[],[],seat,bar=counts,remaining=sizes,plan=plan,bottom=cards('K95'))
        # Keep first-time ONNX loading outside the 100 ms allocation test.
        resnet_policy.propose(plan[0][0])
        def simulate(info,position,move,right,left,*args):
            assert (len(left),len(right))==sizes
            landlord=left if position==1 else right
            assert all(rank in landlord for rank in (5,9,13))
            return 0.
        with patch('engine.rollout',side_effect=simulate) as run:
            deepen(plan[0],4,Event(),seconds=.1)
            assert run.call_count>0
    for seat in (1,2):
        # If the landlord holds the 8, the other farmer has the 6.
        wins,total=evaluate([3,7],[[7],[]],seat,[4],[],[(6,8)],1,known=(8,))
        assert total==1 and wins[0]==0


def test_window():
    root=tk.Tk()
    with TemporaryDirectory() as tmp,patch('advisor.Window.scan'),patch('advisor.SAMPLE_DIR',Path(tmp)/'s'):
        app=advisor.Window(root)
        try:
            app.level.set('精算')
            app.expand()
            app.tabs.select(1)
            root.update()
            hand='D2AAKQJJT87766533'
            def apply(h,l,r,state,sizes,clock=13):
                for _ in range(3):
                    app.apply(((h,l,r),1,state),remaining=sizes,bottom='K95',seconds=clock)
            apply(hand,'876543','','forced',(14,17))
            apply(hand,'876543','KQJT98','wait',(14,11))
            apply(hand,'','KQJT98','forced',(14,11))
            apply(hand,'','T','wait',(14,10))
            apply(hand,'K','T','play',(13,10),3)
            assert app.result.get()=='出 2' and not app.search
            hand=hand.replace('2','')
            apply(hand,'','','wait',(13,10))
            assert app.model_snapshot is None
            def blocked(plan,level,stop,trace,budget):
                stop.wait(2)
                return '8','推演 10 组'
            with patch('advisor.deepen',side_effect=blocked) as task:
                apply(hand,'','','play',(13,10))
                assert app.result.get()=='思考中' and app.search is not None
                assert app.model_snapshot is None
                token=app.stop
                apply(hand,'','','play',(13,10),3)
                assert token.is_set() and app.result.get()=='出 3'
                assert app.model_snapshot['known']=='9'
                assert len(app.model_snapshot['scores'])==5
                assert '右家   地主上家 · 队友   10 张' in app.report.get('1.0','end')
                assert task.call_args.args[-1]==5.4
            app.cancel_search()
            app.level.set('快速')
            apply(hand,'','','play',(13,10),13)
            app.search.result(timeout=5)
            apply(hand,'','','play',(13,10),4)
            assert '推演后评分' in app.report.get('1.0','end')
            app.reset()
            assert not app.session.bottom and app.model_snapshot is None
        finally:
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()


def test_video(path):
    video=cv2.VideoCapture(path)
    for t in [*range(39,53),136,208,382]:
        video.set(0,t*1000)
        table=video.read()[1][398:1187,581:1981]
        expected={136:'A76',208:'K95',382:'AK9'}.get(t,'2KQ')
        assert bottom_cards(table)==expected,t
        if t<53:
            assert turn_seconds(table)==54-t,t
    video.release()


if __name__=='__main__':
    test_allocations()
    test_window()
    if len(sys.argv)>1:
        test_video(sys.argv[1])
    print('V7.2 OK')
