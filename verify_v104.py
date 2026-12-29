"""Exercise the experimental route summaries and the actual review widgets."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from tkinter import Tk
from unittest.mock import patch
import advisor
import engine as e
import loss_replay
import tempo
from decision_log import DecisionLog


def verify():
    assert tempo.settled([24,0],[0,24],24)
    assert not tempo.settled([24,0],[0,24],12)
    assert not tempo.settled([24,20],[0,4],24)
    routes={i:tempo.Routes() for i in range(2)}
    routes[0].add(['3','4','过','5'],24)
    routes[1].add(['5','过','过','3','过','过','8'],24)
    assert routes[1].summary()['leads']==48
    assert '我8' in tempo.description(routes[1].summary())
    costs={0:(3,0,0,0),1:(3,0,0,0)}
    args=(routes,[0,1],[[3],[5]],[.5,.5])
    assert tempo.prefer(*args,[12,12],costs)==1
    assert tempo.prefer(*args,[12,11],costs) is None
    assert not loss_replay.eligible({'actual':None})
    plans=[]
    e.suggest(e.cards('2AAQQJJ843'),[12],[10],0,
              bar=(0,1,1,3,1,1,1,1,3,3,1,1,1,2),remaining=(10,10),plan=plans)
    e._warm_models()
    trace={}
    move,_=e.deepen(plans[0],2,Event(),trace,profile='tempo',sample_cap=24)
    assert trace['trials']==24 and move in trace['initiative'],trace
    assert trace['continuation']['path'][0]==('过' if move=='不出' else move)


def window():
    with TemporaryDirectory() as tmp,patch('advisor.Window.scan'),patch('advisor.SAMPLE_DIR',Path(tmp)/'samples'):
        root=Tk()
        root.withdraw()
        app=advisor.Window(root)
        try:
            row=dict(cards=['3 4 5','', ''],turn=1,seat=0,scores=[['3',.3],['4',.4]],
                     analysis=None,positions=None,sources=None,quick_ms=1,issue='',
                     actual='3',final='3',matched=True,history=[],used_counts=None)
            app.events.review=[row]
            app.events.turn=1
            with patch.object(app.events,'estimate_result',return_value=dict(result='loss',estimated=True)):
                app.events.reset('settled')
            result=dict(checked=1,best=dict(turn=1,actual='3',alternative='4',gap=.3,margin=.1,
                        trials=24,paths=[dict(path=['3','过','过','4']),dict(path=['4','过','过','3'])]))
            app.refresh_review()
            with patch.object(loss_replay,'review',return_value=result):
                app.review_loss()
                end=monotonic()+3
                while monotonic()<end and 'auto_replay' not in row:
                    root.update()
                    sleep(.02)
            text=app.recap.get('1.0','end')
            assert '推测败局' in text and '替代路线模拟' in text,text
            restored=DecisionLog(Path(tmp)/'logs')
            restored.restore_review()
            assert restored.last_review[0]['auto_replay']==result['best']
            assert not loss_replay.review([row],app.route_stop)['checked']
        finally:
            root.destroy()
            app.pool.shutdown()
            app.analysis.shutdown()
            app.replay_pool.shutdown()


if __name__=='__main__':
    verify()
    window()
    print('V10.4 OK')
