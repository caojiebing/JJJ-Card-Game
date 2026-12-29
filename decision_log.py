"""Bounded local traces for live decisions. No images or window metadata."""
import json
import logging
import sqlite3
from contextlib import closing
from collections import Counter
from datetime import datetime
from logging.handlers import RotatingFileHandler
from time import monotonic

from engine import cards, show, get_move_type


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


class DecisionLog:
    def __init__(self, directory):
        self.directory=directory
        self.writer=None
        self.session=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.deal=1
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
        for name in ('decisions.jsonl','decisions.jsonl.1'):
            try:
                with (self.directory/name).open('rb') as f:
                    f.seek(max(0,f.seek(0,2)-1024*1024))
                    lines=f.readlines()
            except OSError:
                continue
            for line in reversed(lines):
                if b'"deal_end"' not in line:
                    continue
                try:
                    data=json.loads(line)
                except (ValueError,UnicodeError):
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
                        if (item.get('session')==data.get('session') and
                                item.get('reviewed_deal')==data.get('deal') and item.get('best')):
                            best=item['best']
                            for row in rows:
                                if row['turn']==best['turn']:
                                    row.update(auto_replay=best,loss_alternative=best['alternative'])
                            break
                    self.last_review=rows
                    self.last_stats=data.get('stats',{})
                    return

    def reset(self,reason='reset'):
        if self.turn or self.pending:
            outcome=self.estimate_result() if reason=='settled' else None
            self.finish(reason)
            if outcome and outcome['result']=='loss':
                loss_review(self.review)
            self.save_cases()
            self.last_review=self.review
            self.last_stats=dict(self.stats)
            self.stats.clear()
            self.write('deal_end',reason=reason,turns=self.turn,review=self.review,stats=self.last_stats,
                       outcome=outcome,version='10.6')
            self.review=[]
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
        if trace.get('history_reset'):
            self.reset('hand_changed')
        elif 'inferred_play' in trace:
            if self.pending and trace.get('extra_turns'):
                self.pending['context']['extra_turns']=trace['extra_turns']
                # A hand delta from the skipped turn does not belong to the previous one.
                self.pending['candidate']=None
            self.finish('next_turn',trace['inferred_play'])
        if not self.pending:
            self.turn+=1
            self.pending=dict(start=monotonic(),suggestions=[],candidate=None,initial=quick)
        self.pending.update(context={k:trace.get(k) for k in
                                     ('sizes','positions','issue','quick_ms','used_counts','sources','model_version','history','bottom','decision_mode','policy_override')},
                            seat=seat,used_cards=trace['used_cards'],quick=quick,
                            scores=trace.get('all_scores',[]),legal=trace.get('legal_moves',[]),
                            reason=trace.get('reason'))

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
                     source=source,matched=actual==final if actual and final else None,
                     changed=len(suggestions)>1,suggestion_ms=suggestion_ms,
                     hand_change_ms=hand_change_ms,response_ms=response_ms)
        self.review.append(dict(turn=self.turn,seat=p['seat'],cards=p['used_cards'],
                                scores=p['scores'],analysis=p.get('analysis'),**p['context'],**summary))
        self.write('turn_end',reason=reason,seat=p['seat'],used_cards=p['used_cards'],
                   suggestions=suggestions,waiting_delta=candidate,next_delta=move,**summary,
                   actual_score=scores.get(actual),final_score=scores.get(final),
                   elapsed_ms=round((monotonic()-p['start'])*1000))
        self.pending=None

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
                changes.append(dict(move=move,display=result,sequence=self.sequence+1,
                                    ms=round((monotonic()-self.pending['start'])*1000)))
        key=(event,data)
        if key==self.previous:
            return
        self.previous=key
        if event in ('search_start','search','cancel','unclear','invalid','search_error'):
            self.stats[event]+=1
        if self.pending and event=='cancel':
            snapshot=data.get('search_snapshot',{})
            part=snapshot.get('latest',snapshot.get('partial',{}))
            self.pending['analysis']=dict(event=event,elapsed_ms=data.get('elapsed_ms',0),
                trials=part.get('trials',0),means=part.get('means'),routes=snapshot.get('routes'))
        if self.pending and event in ('search_start','search','search_error'):
            self.pending['analysis']=dict(event=event,**{k:data.get(k) for k in
                ('elapsed_ms','trials','means','wins','comparison','note','budget','routes','reason',
                 'disagreement','adopted','total','focus','risks','gain','margin','pass_count','tactical','finish_sample','candidates',
                 'resnet_move','resnet_added','resnet_error','initiative','continuation','adaptive','criterion','early_decision','opponents','handoffs','proof_worlds','closing','forced_control','reused_trials')})
        self.sequence+=1
        try:
            if self.writer is None:
                self.directory.mkdir(parents=True,exist_ok=True)
                self.writer=RotatingFileHandler(self.directory/'decisions.jsonl',
                                                maxBytes=8*1024*1024,backupCount=4,encoding='utf-8')
            row=dict(time=datetime.now().isoformat(timespec='milliseconds'),
                     session=self.session,deal=self.deal,turn=self.turn,seq=self.sequence,
                     ms=round((monotonic()-self.started)*1000),event=event,**data)
            line=json.dumps(row,ensure_ascii=False,default=int,allow_nan=False)
            self.writer.emit(logging.makeLogRecord({'msg':line}))
        except (OSError,ValueError,TypeError,OverflowError):
            logging.exception('无法记录牌局')

    def close(self):
        self.reset('closed')
        if self.writer:
            self.writer.close()
