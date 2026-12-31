"""Bounded local traces for live decisions. No images or window metadata."""
import json
import logging
import sqlite3
from uuid import uuid4
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED
from contextlib import closing
from collections import Counter
from datetime import datetime
from logging.handlers import RotatingFileHandler
from time import monotonic

from engine import cards, show, get_move_type
from win_report import add_reports

VERSION='10.18'
RESULTS={'win':'胜','loss':'负',None:'未标记'}


def loss_review(rows):
    """Flag the largest completed search disagreement, without assigning blame."""
    best=None
    for row in rows:
        a=row.get('analysis') or {}
        actual=row.get('actual')
        if (not actual or row.get('issue') or row.get('extra_turns') or
                a.get('event')!='search' or a.get('reason') not in ('improved','endgame','small_gain','uncertain')):
            continue
        scores=dict(a.get('means') or ())
        if a.get('wins') and a.get('total'):
            scores={m:2*w/a['total']-1 for m,w in a['wins']}
        if actual not in scores:
            continue
        alternative=max(scores,key=scores.get)
        gap=scores[alternative]-scores[actual]
        priority=(a['reason']!='uncertain',gap)
        if gap>.1 and (best is None or priority>best[0]):
            best=priority,row,alternative
    if best:
        best[1]['loss_alternative']=best[2]


class LogWriter(RotatingFileHandler):
    def handleError(self, record):
        # The UI must be able to report an unwritable log even in windowed builds.
        raise


def export_logs(directory,target):
    """Compress only the two known log families, oldest first, off the UI thread."""
    target=Path(target)
    files=[directory/(name+suffix) for name in ('operations.txt','decisions.jsonl')
           for suffix in ('.4','.3','.2','.1','')]
    if target.resolve() in [path.resolve() for path in files]:
        raise ValueError('请选择其他保存位置')
    with NamedTemporaryFile(dir=target.parent,delete=False) as temp:
        staging=Path(temp.name)
    try:
        with ZipFile(staging,'w',compression=ZIP_DEFLATED,compresslevel=1) as archive:
            # Bound each read to its snapshot size while the live scanner appends.
            snapshot={p:p.stat() for p in files if p.is_file() and not p.is_symlink()}
            for path,info in snapshot.items():
                with path.open('rb') as source:
                    content=source.read(info.st_size)
                if len(content)!=info.st_size or path.stat().st_ino!=info.st_ino:
                    raise OSError('日志已轮换，请重新导出')
                archive.writestr(path.name,content[:content.rfind(b'\n')+1])
            if not archive.namelist():
                raise OSError('记录不可用')
            add_reports(archive)
        staging.replace(target)
    finally:
        if staging.exists():
            staging.unlink()


class DecisionLog:
    def __init__(self, directory):
        self.directory=directory
        self.writer=None
        self.operations=None
        self.record_failed=False
        self.session=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.deal=1
        self.deal_id=None
        self.last_deal_id=None
        self.last_deal=None
        self.last_result=None
        self.last_estimate=None
        self._clear_hands()
        self.previous=None
        self.turn=0
        self.review=[]
        self.pending=None
        self.sequence=0
        self.started=monotonic()
        self.last_review=[]
        self.stats=Counter()
        self.last_stats={}
        self.loaded=False
        self.case_file=directory/'cases.sqlite3'

    def save_cases(self):
        # A bounded local archive, containing ranks and decisions only.
        cases=[]
        for row in self.review:
            if (row.get('loss_alternative') or row['matched'] is False or row.get('issue') or row.get('extra_turns')
                    or row.get('repaired') or (row.get('analysis') or {}).get('disagreement')):
                cases.append((self.session,self.deal,row['turn'],json.dumps(row,ensure_ascii=False)))
        if not cases:
            return
        try:
            with closing(sqlite3.connect(self.case_file,timeout=.1)) as db,db:
                db.execute('CREATE TABLE IF NOT EXISTS cases(session TEXT,deal INTEGER,turn INTEGER,'
                           'data TEXT,PRIMARY KEY(session,deal,turn))')
                db.executemany('INSERT OR IGNORE INTO cases VALUES(?,?,?,?)',cases)
                db.execute('DELETE FROM cases WHERE rowid NOT IN '
                           '(SELECT rowid FROM cases ORDER BY rowid DESC LIMIT 300)')
        except (sqlite3.Error,ValueError,TypeError):
            logging.exception('疑难牌局存档失败')

    def cases(self):
        if not self.case_file.exists():
            return []
        try:
            with closing(sqlite3.connect(self.case_file,timeout=.1)) as db:
                return [dict(json.loads(data),origin=f'{session[:8]} {session[9:15]} · 第{deal}局')
                        for session,deal,data in db.execute('SELECT session,deal,data FROM cases ORDER BY rowid')]
        except (sqlite3.Error,ValueError,TypeError):
            logging.exception('读取疑难牌局失败')
            return []

    def restore_review(self):
        """Read the most recent compatible summary once, without replaying scans."""
        if self.loaded:
            return
        self.loaded=True
        marks={}
        for name in ('decisions.jsonl','decisions.jsonl.1'):
            try:
                with (self.directory/name).open('rb') as f:
                    f.seek(max(0,f.seek(0,2)-1024*1024))
                    lines=f.readlines()
            except OSError:
                continue
            for line in reversed(lines):
                if b'"deal_end"' not in line and b'"outcome_mark"' not in line:
                    continue
                try:
                    data=json.loads(line)
                except (ValueError,UnicodeError):
                    continue
                if data.get('event')=='outcome_mark':
                    marks.setdefault(data.get('deal_id'),data.get('result'))
                    continue
                rows=data.get('review')
                if rows and all('cards' in r and 'analysis' in r for r in rows):
                    # V7.5 saved history in individual decisions, not in its
                    # summary. Only enrich from the very same session/deal.
                    if any('history' not in r for r in rows):
                        by_turn={r['turn']:r for r in rows}
                        for raw in lines:
                            if b'"decision"' not in raw:
                                continue
                            try:
                                event=json.loads(raw)
                            except ValueError:
                                continue
                            r=by_turn.get(event.get('turn'))
                            if (r and event.get('event')=='decision'
                                    and event.get('deal_id')==data.get('deal_id')
                                    and event.get('session')==data.get('session')
                                    and event.get('deal')==data.get('deal')
                                    and event.get('used_cards')==r['cards']):
                                r['history']=event.get('history')
                                r['bottom']=event.get('bottom')
                    for raw in reversed(lines):
                        if b'"loss_replay"' not in raw:
                            continue
                        try:
                            item=json.loads(raw)
                        except ValueError:
                            continue
                        if (item.get('deal_id')==data.get('deal_id') and
                                item.get('session')==data.get('session') and
                                item.get('reviewed_deal')==data.get('deal') and item.get('best')):
                            best=item['best']
                            for row in rows:
                                if row['turn']==best['turn']:
                                    row.update(auto_replay=best,loss_alternative=best['alternative'])
                            break
                    self.last_review=rows
                    self.last_stats=data.get('stats',{})
                    self.last_deal_id=data.get('deal_id')
                    self.last_deal=data.get('deal')
                    self.last_result=marks.get(self.last_deal_id)
                    self.last_estimate=(data.get('outcome') or {}).get('result')
                    return

    def mark_result(self,deal_id,result):
        if not deal_id or deal_id!=self.last_deal_id or result not in RESULTS:
            return False
        if self.write('outcome_mark',result=result,previous=self.last_result,source='manual'):
            self.last_result=result
            self.operation('标记胜负',RESULTS[result],previous_deal=True)
            return True
        return False

    def _clear_hands(self):
        self.bid_hand=None
        self.bid_candidate=None
        self.play_hand=None
        self.play_seat=None

    def start_deal(self,reason):
        if self.deal_id is None:
            self.deal_id=uuid4().hex
            self.write('deal_start',reason=reason,version=VERSION)

    def track_deal(self,hand,seat,state,accepted):
        """Keep ambiguous redeal frames out of the previous deal until confirmed."""
        if state=='settled' or not hand or '?' in hand:
            self.bid_candidate=None
            return True
        if state.startswith('bid'):
            if len(hand)!=17:
                return False
            ranks=cards(hand)
            # Seat voting is unavailable before the landlord is known.
            if self.bid_hand and self.bid_hand!=ranks:
                if self.bid_candidate!=ranks:
                    self.bid_candidate=ranks
                    return False
                self.reset('redealt')
            self.start_deal('bidding')
            self.bid_hand=ranks
            self.bid_candidate=None
            return True
        self.bid_candidate=None
        if seat<0:
            return True
        ranks=cards(hand)
        reason=None
        if self.bid_hand:
            # Winning the bid adds three cards to the same hand.
            if len(ranks)>=17 and Counter(self.bid_hand)-Counter(ranks):
                reason='redealt'
        elif self.play_hand:
            if seat!=self.play_seat:
                reason='seat_changed'
            elif (seat==0 and not self.turn and len(self.play_hand)==17 and len(ranks)==20
                  and not Counter(self.play_hand)-Counter(ranks)):
                # The three public cards were just added to our original hand.
                pass
            elif Counter(ranks)-Counter(self.play_hand):
                reason='hand_changed'
        if reason:
            if not accepted:
                return False
            self.reset(reason)
        self.start_deal('table')
        if accepted:
            self.bid_hand=None
            self.play_hand=ranks
            self.play_seat=seat
        return True

    def reset(self,reason='reset',reading=None):
        if self.deal_id or self.turn or self.pending:
            self.start_deal('observed')
            outcome=self.estimate_result() if reason=='settled' else None
            if reason=='settled' and reading and self.turn:
                if reading.get('conflict'):
                    outcome=None
                elif reading.get('result') in ('win','loss'):
                    if outcome and outcome['result']!=reading['result']:
                        reading=dict(reading,conflict=True)
                        outcome=None
                    else:
                        outcome=dict(estimated=True,source='settlement_ocr',**reading)
            self.finish(reason)
            if outcome and outcome['result']=='loss':
                loss_review(self.review)
            self.save_cases()
            stats=dict(self.stats)
            if self.review:
                self.last_review=self.review
                self.last_stats=stats
                self.last_deal_id=self.deal_id
                self.last_deal=self.deal
                self.last_result=None
                self.last_estimate=(outcome or {}).get('result')
            self.stats.clear()
            self.write('deal_end',reason=reason,turns=self.turn,review=self.review,stats=stats,
                       outcome=outcome,settlement=reading,version=VERSION)
            self.review=[]
            self.deal_id=None
            self._clear_hands()
            self.deal+=1
            self.turn=0
            self.previous=None
            return outcome

    def estimate_result(self):
        """Settlement alone does not identify a winner. Keep inference separate from actual moves."""
        p=self.pending
        if not p or p['context'].get('issue') or p['seat'] not in (0,1,2):
            return None
        table=p.get('table')
        if not table and p['reason']=='finish' and p['suggestions'] and not p['candidate']:
            if p['suggestions'][-1]['move']==p['used_cards'][0]:
                return dict(estimated=True,winner='self',result='win',source='finish_then_settled')
        if not table or not p.get('before_table'):
            return None
        right,left,_=table
        if bool(right)==bool(left):
            return None
        side=0 if left else 1
        try:
            last=cards(left or right)
        except ValueError:
            return None
        if p['before_table'][side]!=len(last) or get_move_type(last)['type']==15:
            return None
        winner=1 if left else 2
        return dict(estimated=True,winner='left' if left else 'right',
                    result='win' if p['seat'] and p['seat']!=winner else 'loss',
                    source='observed_remaining')

    def begin(self,trace,quick,seat):
        if trace.get('history_reset') and (self.turn or self.pending):
            self.reset('hand_changed')
        self.start_deal('decision')
        if 'inferred_play' in trace and not trace.get('history_reset'):
            if self.pending and trace.get('invalid_transition'):
                self.pending['context']['transition_conflict']=True
            if self.pending and trace.get('extra_turns'):
                self.pending['context']['extra_turns']=trace['extra_turns']
                # A hand delta from the skipped turn does not belong to the previous one.
                self.pending['candidate']=None
                self.pending['candidate_ms']=None
            self.finish('next_turn',trace['inferred_play'])
        if not self.pending:
            self.turn+=1
            self.pending=dict(start=monotonic(),suggestions=[],candidate=None,initial=quick)
        if trace.get('reason')=='inference_pending' and self.pending['suggestions']:
            # A correction can be overtaken by the actual play. Keep the
            # published scores and their original input until it completes.
            return
        if self.pending['initial']=='思考中' and trace.get('reason')!='inference_pending':
            self.pending['initial']=quick
        # A pending inference and its completion describe the same turn.
        previous=self.pending.get('context',{})
        bottom_changed=(previous.get('bottom') is not None and trace.get('bottom') is not None
                        and previous['bottom']!=trace['bottom'])
        self.pending.update(context={k:trace.get(k) for k in
                                     ('sizes','positions','issue','quick_ms','inference_ms','used_counts','sources','model_version','history','bottom','decision_mode','policy_override',
                                      'target','legal','reliable','known','bombs','bottom_conflict','recovered',
                                      'level','profile','model','clock_used','gaps','incomplete')},
                            seat=seat,used_cards=trace['used_cards'],quick=quick,
                            scores=trace.get('all_scores',[]),legal=trace.get('legal_moves',[]),
                            reason=trace.get('reason'))
        if bottom_changed:
            self.pending['context']['bottom_updated']=True
        for key in ('recovered','bottom_updated','repaired','transition_conflict'):
            if trace.get(key) or previous.get(key):
                self.pending['context'][key]=trace.get(key) or previous[key]

    def observe(self,hand):
        # A stable smaller hand can be the only evidence if an opponent wins.
        if not self.pending or not hand or '?' in hand:
            return
        before=Counter(cards(self.pending['used_cards'][0]))
        after=Counter(cards(hand))
        candidate=show(sorted((before-after).elements())) if after<before else None
        if candidate!=self.pending['candidate']:
            self.pending['candidate']=candidate
            self.pending['candidate_ms']=(round((monotonic()-self.pending['start'])*1000)
                                          if candidate else None)
            self.write('hand_delta',candidate=candidate,hand_after=hand)

    def finish(self,reason,move=None):
        p=self.pending
        if not p:
            return
        candidate=p['candidate']
        actual=move or candidate
        source='next_hand' if move else 'waiting_hand' if candidate else 'unknown'
        scores=dict(p['scores'])
        legal=scores or p['legal']
        if (candidate and move and candidate!=move) or (legal and actual and actual not in legal):
            source='conflict'
            actual=None
        if p['reason'] in ('forced_button','no_response') and actual not in (None,'不出'):
            source='conflict'
            actual=None
        suggestions=p['suggestions']
        final=suggestions[-1]['move'] if suggestions else None
        suggestion_ms=suggestions[-1]['ms'] if suggestions else None
        hand_change_ms=p.get('candidate_ms')
        response_ms=(hand_change_ms-suggestion_ms
                     if hand_change_ms is not None and suggestion_ms is not None else None)
        summary=dict(initial=p['initial'],quick=p['quick'],final=final,actual=actual,
                     decision_reason=p['reason'],suggestion_seconds=p.get('suggestion_seconds'),
                     response_status=p.get('response_status'),
                     source=source,matched=actual==final if actual and final else None,
                     changed=len(suggestions)>1,suggestion_ms=suggestion_ms,
                     hand_change_ms=hand_change_ms,response_ms=response_ms)
        self.review.append(dict(deal_id=self.deal_id,turn=self.turn,seat=p['seat'],cards=p['used_cards'],
                                scores=p['scores'],analysis=p.get('analysis'),**p['context'],**summary))
        self.write('turn_end',reason=reason,seat=p['seat'],used_cards=p['used_cards'],
                   suggestions=suggestions,waiting_delta=candidate,next_delta=move,**summary,
                   actual_score=scores.get(actual),final_score=scores.get(final),
                   elapsed_ms=round((monotonic()-p['start'])*1000))
        self.pending=None

    def operation(self,action,detail='',*,previous_deal=False):
        try:
            if self.operations is None:
                self.directory.mkdir(parents=True,exist_ok=True)
                self.operations=LogWriter(self.directory/'operations.txt',
                    maxBytes=1024*1024,backupCount=4,encoding='utf-8')
            stamp=datetime.now().isoformat(sep=' ',timespec='milliseconds')
            location=f'第{self.deal}局 第{self.turn}轮' if self.deal_id else '局外'
            deal_id=self.deal_id
            if previous_deal:
                location=f'第{self.last_deal}局 复盘'
                deal_id=self.last_deal_id
            line=f'{stamp}\t{self.session}\t{location}\t{self.sequence}\t{action}\t{detail}\t{deal_id or "-"}'
            self.operations.emit(logging.makeLogRecord({'msg':line}))
        except (OSError,ValueError):
            self.record_failed=True
            logging.exception('无法写入操作记录')

    def write(self,event,**data):
        if self.pending and event=='table_observed':
            if not data['left'] and not data['right']:
                self.pending['before_table']=data.get('observed')
                self.pending['seen_play']=False
            elif self.pending.get('seen_play'):
                self.pending['before_table']=None
            else:
                self.pending['seen_play']=True
        if self.pending and event in ('frame','decision','search','search_error'):
            result=data.get('result','')
            move='不出' if result in ('要不起','建议过牌') else result[2:] if result.startswith('出 ') else None
            changes=self.pending['suggestions']
            if move and (not changes or move!=changes[-1]['move']):
                self.pending['suggestion_seconds']=data.get('clock_used',data.get('publish_seconds'))
                self.pending['response_status']=data.get('progress') or data.get('reason') or event
                changes.append(dict(move=move,display=result,sequence=self.sequence+1,
                                    ms=round((monotonic()-self.pending['start'])*1000),
                                    seconds=self.pending['suggestion_seconds'],event=event))
        key=(event,data)
        if key==self.previous and event!='outcome_mark':
            return
        self.previous=key
        if event in ('search_start','search','cancel','unclear','invalid','search_error'):
            self.stats[event]+=1
        if self.pending and event=='cancel':
            snapshot=data.get('search_snapshot',{})
            part=snapshot.get('latest',snapshot.get('partial',{}))
            self.pending['analysis']=dict(event=event,reason=data.get('reason'),elapsed_ms=data.get('elapsed_ms',0),
                profile=snapshot.get('profile'),level=snapshot.get('level'),
                trials=part.get('trials',0),means=part.get('means'),routes=snapshot.get('routes'))
        if self.pending and event in ('search_start','search','search_error'):
            self.pending['analysis']=dict(event=event,**{k:data.get(k) for k in
                ('elapsed_ms','trials','means','wins','comparison','note','budget','routes','reason',
                 'disagreement','adopted','total','focus','risks','gain','margin','pass_count','tactical','finish_sample','candidates',
                 'resnet_move','resnet_added','resnet_error','initiative','continuation','adaptive','criterion','early_decision','opponents','handoffs','proof_worlds','closing','forced_control','reused_trials',
                 'profile','level','publish_seconds','adoption_blockers','exit_risk','exit_basis','preview_ms',
                 'check_trials','check_net','clock_missing','terminal')})
        self.sequence+=1
        if event=='deal_start':
            self.operation('本局开始',{'bidding':'叫分','table':'识别到牌桌','decision':'首次决策'}.get(data['reason'],'首次记录'))
        elif event=='decision' and data.get('used_cards'):
            hand,left,right=data['used_cards']
            for right_move,left_move,own in data.get('extra_turns',()):
                self.operation('补记跳过回合',f"右家 {right_move or '过'}，左家 {left_move or '过'}，我方 {own or '过'}")
            self.operation('出牌决策',f"手牌 {hand}，左家 {left or '–'}，右家 {right or '–'}，初评 {data.get('quick')}，显示 {data.get('result')}")
        elif event=='frame' and data.get('bid_minimum'):
            self.operation('叫分建议',f"手牌 {data['frame'][0][0]}，最低 {data['bid_minimum']} 分，{data['result']}")
        elif event=='table_observed':
            self.operation('牌桌变化',f"左家 {data['left'] or '–'}，右家 {data['right'] or '–'}，手牌 {data['hand']}")
        elif event=='hand_delta':
            self.operation('手牌变化',f"疑似出牌 {data['candidate'] or '待核对'}，剩余 {data['hand_after']}")
        elif event=='suspend':
            self.operation('暂失牌桌',data['hand'])
        elif event=='reconnect':
            self.operation('重新连接',f"{data['elapsed_ms']} ms，"+('待核对' if data.get('uncertain') else '已恢复'))
        elif event=='history_repaired':
            self.operation('修复出牌记录',data['move'])
        elif event in ('search','cancel','search_start'):
            action={'search':'推演完成','cancel':'推演中断','search_start':'开始推演'}[event]
            detail=f"预算 {data.get('budget')} 秒" if event=='search_start' else f"{data.get('elapsed_ms')} ms"
            if event=='search':
                detail+=f"，{data.get('trials',0)} 组，显示 {data.get('result')}"
            elif event=='cancel':
                detail+=f"，{data.get('reason','未知原因')}"
            self.operation(action,detail)
        elif event=='turn_end':
            self.operation('回合结束',f"建议 {data['final'] or '未知'}，识别实出 {data['actual'] or '未知'}")
        elif event=='deal_end':
            reasons={'settled':'结算','bidding':'新局叫分','redealt':'重新发牌','closed':'关闭助手',
                     'seat_changed':'地主变化','hand_changed':'手牌变化','table_lost':'牌桌丢失',
                     'different_deal':'重连后换局','reset':'手动重置'}
            estimate=(data.get('outcome') or {}).get('result')
            self.operation('本局结束',reasons.get(data['reason'],data['reason'])+
                           ('，推测'+RESULTS[estimate] if estimate else '，胜负未知'))
        elif event in ('search_error','scan_error'):
            self.operation('推演异常' if event=='search_error' else '识别异常',data['error'])
        try:
            if self.writer is None:
                self.directory.mkdir(parents=True,exist_ok=True)
                self.writer=LogWriter(self.directory/'decisions.jsonl',
                                      maxBytes=8*1024*1024,backupCount=4,encoding='utf-8')
            replay=event in ('loss_replay','outcome_mark')
            row=dict(time=datetime.now().isoformat(timespec='milliseconds'),
                     session=self.session,deal=self.last_deal if replay else self.deal,
                     deal_id=self.last_deal_id if replay else self.deal_id,
                     turn=0 if replay else self.turn,seq=self.sequence,
                     ms=round((monotonic()-self.started)*1000),event=event,**data)
            line=json.dumps(row,ensure_ascii=False,default=int,allow_nan=False)
            self.writer.emit(logging.makeLogRecord({'msg':line}))
            return True
        except (OSError,ValueError,TypeError,OverflowError):
            self.previous=None
            self.record_failed=True
            logging.exception('无法记录牌局')

    def close(self):
        self.reset('closed')
        self.operation('退出助手')
        if self.operations:
            self.operations.close()
        if self.writer:
            self.writer.close()
