"""Exercise the settings export without capturing the desktop or sending files."""
import csv
import io
import json
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch
from uuid import UUID
from zipfile import ZipFile

import advisor


def verify_report():
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        log=advisor.DecisionLog(folder)
        trace=dict(used_cards=['3 4','',''],all_scores=[('3',.3),('4',.1)],legal=2,
                   level=4,clock_used=12,profile='classic',reason='model',reliable=True)
        def play():
            log.begin(trace,'出 3',0)
            log.write('decision',result='思考中',quick='出 3',**trace)
            log.write('search',result='出 4',comparison='出 4',publish_seconds=9,
                      elapsed_ms=120,trials=40,reason='improved',disagreement=True,adopted=True)
            log.observe('3')
            with patch.object(log,'estimate_result',return_value=dict(result='loss',estimated=True)):
                log.reset('settled')
            return log.last_deal_id

        first=play()
        log.writer.doRollover()
        assert log.mark_result(first,'win')
        second=play()
        assert not log.mark_result(first,'loss')
        assert log.mark_result(second,'win') and log.mark_result(second,None)
        log.begin(trace,'出 3',0)
        log.write('cancel',reason='暂停识别',elapsed_ms=10)
        log.close()
        with (folder/'decisions.jsonl').open('ab') as f:
            f.write(b'invalid\n{"event":')
        target=folder/'test.zip'
        advisor.export_logs(folder,target)
        with ZipFile(target) as z:
            stats=z.read('胜率分析.txt').decode('utf-8-sig')
            assert '人工确认 1，仅推测 1，未知 1' in stats and '确认胜率  1/1' in stats
            assert '暂停识别' in stats and '无法解析的日志行 1' in stats
            turns=list(csv.DictReader(io.StringIO(z.read('回合明细.csv').decode('utf-8-sig'))))
            assert len(turns)==3 and turns[0]['建议剩余秒']=='9' and turns[0]['改用推演']=='是'
            assert turns[0]['我方结果']=='胜' and turns[1]['我方结果']=='负'
            assert turns[1]['结果来源']=='系统推测' and turns[-1]['结果来源']=='未知'
            assert turns[0]['纳入一致率']=='是' and turns[-1]['纳入一致率']=='否'
            assert all(None not in row for row in turns)


def verify_deals(app):
    def see(hand,state,seat=-1):
        for _ in range(3):
            app.apply(((hand,'',''),seat,state))
        return app.events.deal_id

    first=see('DX22AAKKQQJJ99887','bid1')
    assert first and see('DX22AAKKQQJJ99887','bid2')==first
    app.apply((('33445566778899TJK','',''),-1,'bid1'))
    assert see('DX22AAKKQQJJ99887','bid1')==first
    second=see('33445566778899TJK','bid1')
    assert second!=first
    assert see('DX233445566778899TJK','wait',0)==second
    assert see('','settled',0) is None
    assert see('','settled',0) is None
    third=see('AK63','play',0)
    app.toggle()
    app.toggle()
    assert see('AK63','play',0)==third
    assert see('AK6','wait',0)==third
    fourth=see('33445566778899TJK','wait',0)
    assert len({first,second,third,fourth})==4
    assert all(UUID(hex=key).version==4 for key in (first,second,third,fourth))
    app.events.write('loss_replay',reviewed_deal=app.events.last_deal,estimated=True,best=None)
    app.events.operation('核对新局')
    return [first,second,third,fourth]


def verify():
    with TemporaryDirectory() as tmp, patch('advisor.Window.scan'), \
            patch('advisor.SAMPLE_DIR',Path(tmp)/'samples'), \
            patch('advisor.LEVEL_FILE',Path(tmp)/'strength.txt'), \
            patch('advisor.filedialog.asksaveasfilename') as save, \
            patch('advisor.messagebox.showinfo') as success, \
            patch('advisor.messagebox.showerror') as failure:
        directory=Path(tmp)/'logs'
        # Two installations can have the same clock and local deal number.
        with patch('decision_log.datetime',wraps=datetime) as clock:
            clock.now.return_value=datetime(2026,12,30,12,0)
            previous=advisor.DecisionLog(directory)
            previous.start_deal('table')
            previous_id=previous.deal_id
            previous.operation('上次运行')
            previous.reset('closed')
            previous.operations.doRollover()
            previous.writer.doRollover()
            previous.close()
            root=tk.Tk()
            app=advisor.Window(root)
        assert previous.session==app.events.session
        (directory/'private.png').write_bytes(b'private')
        (directory/'other.sqlite3').write_bytes(b'private')
        target=Path(tmp)/'records.zip'

        def export(path):
            save.return_value=str(path)
            app.export_button.invoke()
            deadline=monotonic()+5
            while app.export_button.cget('state')=='disabled':
                assert monotonic()<deadline
                root.update()
                sleep(.01)

        try:
            app.open_tab(3)
            root.update()
            assert app.export_button.winfo_ismapped()
            assert app.export_button.winfo_x()>=app.export_button.master.winfo_children()[0].winfo_width()
            export('')
            assert not target.exists() and not success.called
            app.toggle()
            app.change_level()
            app.start_trial()
            app.role.current(0)
            app.fields[0].set('33')
            app.manual()
            app.toggle()
            ids=verify_deals(app)
            assert previous_id not in ids
            app.open_tab(2)
            root.update()
            assert app.outcome_id==ids[2] and app.outcome_box.instate(['readonly'])
            assert app.outcome_box.winfo_x()+app.outcome_box.winfo_width()<=app.route_button.winfo_x()
            for index in (1,0,2):
                app.outcome_box.current(index)
                app.outcome_box.event_generate('<<ComboboxSelected>>')
                root.update()
            assert app.events.last_result=='loss' and app.events.deal_id==ids[3]
            restored=advisor.DecisionLog(directory)
            restored.restore_review()
            assert restored.last_deal_id==ids[2] and restored.last_result=='loss'
            app.open_tab(3)
            app.events.write('resume')
            export(Path(tmp)/'missing'/'failed.zip')
            failure.assert_called_once()
            export(target)
            success.assert_called_once()
            with ZipFile(target) as archive:
                assert archive.testzip() is None
                assert set(archive.namelist())=={'operations.txt','operations.txt.1',
                                                '胜率分析.txt','牌局汇总.csv','回合明细.csv',
                                                'decisions.jsonl','decisions.jsonl.1'}
                def rows(name):
                    return list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))
                deals=rows('牌局汇总.csv')
                assert len(deals)==4 and deals[-1]['局号']==ids[2]
                assert deals[-1]['我方结果']=='负' and deals[-1]['结果来源']=='人工确认'
                assert deals[1]['叫分手牌'] and deals[1]['最低分→建议分']
                assert '确认胜率  0/1' in archive.read('胜率分析.txt').decode('utf-8-sig')
                assert all(t['局号']==ids[2] and t['我方结果']=='负' for t in rows('回合明细.csv'))
                assert '上次运行' in archive.read('operations.txt.1').decode()
                lines=archive.read('operations.txt').decode().splitlines()
                actions=[line.split('\t')[4] for line in lines]
                for action in ('启动助手','暂停识别','切换思考强度','手动计算','恢复识别','导出操作记录',
                               '标记胜负','叫分建议','出牌决策','手牌变化','牌桌变化'):
                    assert action in actions,lines
                assert '建议 3 3' in next(line for line in lines if '手动计算' in line)
                event=json.loads(archive.read('decisions.jsonl').splitlines()[-1])
                assert lines[-1].split('\t')[1]==event['session']
                assert int(lines[-1].split('\t')[3])==event['seq']
                assert lines[-1].split('\t')[-1]==event['deal_id']==ids[-1]
                records=[json.loads(line) for line in archive.read('decisions.jsonl').splitlines()]
                assert [r['result'] for r in records if r['event']=='outcome_mark']==['win',None,'loss']
                assert [r['deal_id'] for r in records if r['event']=='deal_start']==ids
                ends=[r for r in records if r['event']=='deal_end']
                assert [r['deal_id'] for r in ends]==ids[:-1]
                assert ends[-1]['review'] and all(r['deal_id']==ids[2] for r in ends[-1]['review'])
                replay=next(r for r in records if r['event']=='loss_replay')
                assert replay['deal_id']==ids[2] and replay['reviewed_deal']==3
                assert all(r['deal_id']==ids[r['deal']-1] for r in records if r['deal_id'])
                assert [line.split('\t')[-1] for line in lines if '\t本局开始\t' in line]==ids
        finally:
            root.destroy()
            app.pool.shutdown()
            app.analysis.shutdown()
        assert '退出助手' in (directory/'operations.txt').read_text(encoding='utf8')


if __name__=='__main__':
    verify_report()
    verify()
    print('Operation export OK')
