"""Replay decisions through the live UI without capturing a desktop."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import Tk
from unittest.mock import patch

import advisor


def verify():
    with TemporaryDirectory() as tmp, patch('advisor.Window.scan'), \
            patch('advisor.SAMPLE_DIR',Path(tmp)/'samples'):
        root=Tk()
        root.withdraw()
        app=advisor.Window(root)
        def see(hand,state='play',left='',right=''):
            for _ in range(3):
                app.apply(((hand,left,right),0,state),seconds=10)
        try:
            app.level.current(0)
            see('AK63')
            first=app.result.get()
            actual='3' if first!='出 3' else '6'
            hand='AK63'.replace(actual,'')
            see(hand,'wait')
            see(hand,'forced','D')
            see(hand,'wait',right='4')
            see(hand,'play','5','4')
            see('AK','wait')
            app.reset()
            see('33')
            see('','wait')
        finally:
            root.destroy()
            app.analysis.shutdown()
            app.pool.shutdown()
        path=Path(tmp)/'logs'/'decisions.jsonl'
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        assert [r['seq'] for r in rows]==list(range(1,len(rows)+1))
        turns=[r for r in rows if r['event']=='turn_end']
        assert [(r['deal'],r['turn']) for r in turns]==[(1,1),(1,2),(1,3),(2,1)],turns
        assert turns[0]['actual']==actual and turns[0]['matched'] is False
        assert turns[0]['actual_score'] is not None and turns[0]['final']==first[2:]
        assert turns[1]['actual']=='不出' and turns[1]['matched']
        assert turns[2]['source']==('waiting_hand' if actual=='3' else 'conflict')
        assert turns[3]['final']=='3 3' and turns[3]['actual'] is None
        assert turns[3]['matched'] is None
        deals=[r for r in rows if r['event']=='deal_end']
        assert deals[0]['review'][1]['actual']=='不出'
        assert deals[1]['review'][0]['source']=='unknown'


def verify_display():
    with TemporaryDirectory() as tmp:
        log=advisor.DecisionLog(Path(tmp))
        trace=dict(used_cards=['3 4 5','',''],all_scores=[('3',.2),('4',.1)])
        log.begin(trace,'出 3',0)
        log.write('decision',result='思考中')
        log.write('search',result='出 4')
        log.write('frame',result='出 3')
        log.finish('next_turn','4')
        log.begin(trace,'出 3',0)
        log.write('decision',result='思考中')
        log.observe('35')
        log.finish('next_turn','3')
        log.close()
        lines=(Path(tmp)/'decisions.jsonl').read_text(encoding='utf-8').splitlines()
        a,b=json.loads(lines[-1])['review']
        assert a['changed'] and a['final']=='3' and not a['matched']
        assert b['final'] is None and b['actual'] is None and b['source']=='conflict'


if __name__=='__main__':
    verify()
    verify_display()
    print('Decision log OK')
