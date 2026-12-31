"""Pure live and offline decisions must use the same validated observation."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from zipfile import ZipFile
from unittest.mock import patch, MagicMock

if sys.platform!='win32':
    import ctypes
    with patch.object(ctypes,'windll',MagicMock(),create=True):
        import advisor
else:
    import advisor

import engine as e
from action_history import ActionTrail
from verify_endgame import counts


def observe(game,hand,left='',right='',state='play',sizes=(17,17)):
    frame=((hand,left,right),0,state)
    for _ in range(2):
        trace={}
        game.update(frame,remaining=sizes,instant=True,trace=trace)
        if 'reason' in trace:
            break
    return trace


def history():
    # Our 3, right joker, left pass, forced pass by us, right 4, left pass.
    h='33445566778899TTJJQQ'
    game=advisor.Advisor()
    observe(game,h)
    observe(game,h[1:],right='D',state='wait',sizes=(17,16))
    t=observe(game,h[1:],right='4',sizes=(17,15))
    assert t['extra_turns']==[['大王','','']] and t['reliable']
    assert game.history==[([],[],[3]),([30],[],[])]
    assert game.counter.sizes==(17,15)
    old=(e.cards(h),[],[])
    current=(e.cards(h[1:]),[],[4])
    trail=ActionTrail()
    for m in ('D','X'):
        trail.observe(((h[1:],'',m),0,'wait'),(17,16),True)
    assert not trail.missed_pass(old,current,(17,17),(17,15))  # ambiguous
    assert not trail.missed_pass(old,current,(17,17),(None,15))
    with patch.object(advisor,'suggest',side_effect=AssertionError('invalid input')):
        game=advisor.Advisor()
        t=observe(game,'34466789JQKA2','6',sizes=(7,2))
        assert t['reason']=='missing_history' and '核对' in game.message
        assert not game.plan


def bottom():
    game=advisor.Advisor()
    h='33445566778899TTJJQQ'
    observe(game,h)
    game.observe_bottom('345')
    assert not game.bottom
    game.observe_bottom('345')
    first=observe(game,h)
    assert first['bottom_updated'] and game.used_bottom==(3,4,5)
    for _ in range(3):
        game.observe_bottom('AAA')
    assert game.bottom==(3,4,5)
    for _ in range(2):
        game.observe_bottom('456')
    assert game.bottom==(3,4,5)
    game.observe_bottom('456')
    changed=observe(game,h)
    assert changed['bottom_updated'] and changed['bottom']=='4 5 6'
    assert not game.history and game.used_bottom==(4,5,6)


def replay():
    for hand,seat,pool,sizes in [('34567',0,'8877',(2,2)),('34Q',1,'789',(2,1))]:
        row=dict(cards=[hand,'',''],seat=seat,history=[],model_version=e.PURE_MODEL,
                 used_counts=[counts(e.cards(pool)),sizes])
        def choose(info,bottom):
            return e.np.array([1. if m==[4] else .995 for m in info.legal_actions])
        with patch.object(e.fpdou_policy,'scores',side_effect=choose):
            info,_,_,_,best,scores=e.replay_plan(row)
            assert info.legal_actions[best]==[4] and best==scores.argmax()
            assert not e.replay_plan(dict(row,model_version='FPDou WP'))


def asynchronous():
    h='33445566778899TTJJQQ'
    frame=((h,'',''),0,'play')
    started=Event()
    release=Event()
    def slow(*args):
        started.set()
        assert release.wait(5)
        return '出 3',dict(reason='pure')
    with ThreadPoolExecutor(1) as pool,patch.object(advisor,'score_live',slow):
        game=advisor.Advisor()
        game.seat=0
        game.previous=frame
        assert game.update(frame,instant=True,executor=pool)=='思考中'
        assert started.wait(2)
        old=game.pending_score[0]
        game.reset()
        release.set()
        old.result(timeout=5)
        assert game.message=='等待发牌' and not game.pending_score and not game.decision


def live():
    # Drive the production scan handler without a desktop capture.
    with TemporaryDirectory() as tmp,ThreadPoolExecutor(1) as pool:
        folder=Path(tmp)
        app=advisor.Window.__new__(advisor.Window)
        app.session=advisor.Advisor()
        app.counter=app.session.counter
        app.events=advisor.DecisionLog(folder)
        app.live=True
        app.detail=False
        app.analysis=pool
        app.stop=Event()
        app.loss_stop=Event()
        app.vote=advisor.Vote()
        app.previous_sizes=app.last_clock=app.suspended=app.model_snapshot=None
        app.active_key=app.search=app.final_move=app.completed_report=None
        app.confirmed_seat=-1
        app.last_hand=''
        app.fields=[]
        for field in ('result','status','role','progress','render','table_info','show_model','clear_table'):
            setattr(app,field,MagicMock())
        app.progress.get.return_value='纯模型'
        h='33445566778899TTJJQQ'
        def scan(hand=h,right='',sizes=(17,17),bottom=''):
            app.apply(((hand,'',right),0,'play'),remaining=sizes,bottom=bottom,seconds=12)
        def finish(**kwargs):
            assert app.session.pending_score
            app.session.pending_score[0].result(timeout=10)
            scan(**kwargs)
            assert not app.session.pending_score
            assert app.session.decision['reason']=='pure'
            assert app.final_move==app.session.message
        scan()
        scan()
        finish()
        first=app.final_move
        scan(bottom='345')
        scan(bottom='345')
        finish(bottom='345')
        assert app.session.decision['bottom']=='3 4 5'
        assert app.events.turn==1 and app.events.pending['initial']==first
        assert app.events.pending['context']['bottom_updated']
        # Return directly to a new decision after a short disconnect.
        app.hold_table()
        follow=dict(hand=h[1:],right='4',sizes=(17,16))
        scan(**follow)
        scan(**follow)
        finish(**follow)
        assert app.events.turn==2 and app.events.review[0]['repaired']=='3'
        assert app.session.history==[([],[],[3])] and not app.session.gaps
        app.events.reset()
        assert app.events.mark_result(app.events.last_deal_id,'loss')
        app.events.close()
        advisor.export_logs(folder,folder/'log.zip')
        with ZipFile(folder/'log.zip') as archive:
            report=archive.read('胜率分析.txt').decode('utf-8-sig')
            for item in ('底牌更新 1 轮','补记出牌 1 轮','纯模型后台决策 2 轮','人工确认负局排查'):
                assert item in report,report


if __name__=='__main__':
    with patch.object(advisor,'PURE',True),patch.object(advisor,'MODEL_NAME',e.PURE_MODEL),patch.object(advisor,'SEARCH_PROFILE','pure'):
        history()
        bottom()
        replay()
        asynchronous()
        live()
    print('Live FPDou OK')
