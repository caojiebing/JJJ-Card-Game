"""Offline summaries derived from exactly the JSONL snapshot in an export."""
import csv
import json
from collections import Counter, defaultdict
from io import StringIO
from math import ceil
from statistics import median


ROLES={0:'地主',1:'地主下家',2:'地主上家'}
LEVELS={0:'即时',1:'快速',2:'深度',3:'加强',4:'精算'}
RESULTS={'win':'胜','loss':'负',None:'未知'}


def csv_bytes(header,rows):
    output=StringIO(newline='')
    writer=csv.writer(output)
    writer.writerow(header.split())
    for row in rows:
        # Card text and labels are data even when a file is opened in Excel.
        writer.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@'))
                         else v for v in row])
    return output.getvalue().encode('utf-8-sig')


def collect(archive):
    deals={}
    marks={}
    skipped=0
    for name in archive.namelist():
        if not name.startswith('decisions.jsonl'):
            continue
        with archive.open(name) as source:
            for line in source:
                try:
                    r=json.loads(line)
                except (ValueError,UnicodeError):
                    skipped+=1
                    continue
                if not isinstance(r,dict) or 'session' not in r or 'deal' not in r:
                    skipped+=1
                    continue
                key=r.get('deal_id') or f"{r['session']}-{r['deal']}"
                event=r.get('event')
                if event=='outcome_mark':
                    marks[key]=r.get('result')
                    continue
                if event=='loss_replay':
                    if key in deals and r.get('best'):
                        best=r['best']
                        deals[key]['turns'][best['turn']]['loss_alternative']=best.get('alternative')
                    continue
                if event not in ('deal_start','frame','decision','turn_end','deal_end','search','cancel','search_error','preview'):
                    continue
                if event=='frame' and not r.get('bid_minimum'):
                    continue
                if key not in deals:
                    deals[key]=dict(turns=defaultdict(dict),bids=[],start=r.get('time'),end={})
                deal=deals[key]
                if event=='frame':
                    bid=(r['bid_minimum'],r['bid_suggestion'])
                    if not deal['bids'] or deal['bids'][-1]!=bid:
                        deal['bids'].append(bid)
                    deal['bid_hand']=r['frame'][0][0]
                    deal['bid_policy']=r.get('bid_policy')
                elif event=='deal_end':
                    deal['end']=r
                    for row in r.get('review',[]):
                        deal['turns'][row['turn']].update(row)
                elif r.get('turn'):
                    turn=deal['turns'][r['turn']]
                    if event=='decision':
                        turn.update({k:r.get(k) for k in ('level','model','profile','clock_used','legal',
                            'reliable','incomplete','gaps','confirmed_sizes','bottom_conflict','bombs','target')})
                        turn.update(decision_reason=r.get('reason'),decision_time=r.get('time'))
                    elif event=='preview':
                        turn['preview_ms']=r.get('elapsed_ms')
                    elif event=='turn_end':
                        turn.update(r)
                        turn['cards']=r.get('used_cards')
                    elif event in ('search','cancel','search_error'):
                        turn['analysis']=r
    return deals,marks,skipped


def combined(values):
    return ' / '.join(dict.fromkeys(v for v in values if v)) or '未知'


def yes(value):
    return '' if value is None else '是' if value else '否'


def add_reports(archive):
    deals,marks,skipped=collect(archive)
    games=[]
    turns=[]
    totals=Counter()
    groups=defaultdict(Counter)
    missing=Counter()
    issues=Counter()
    loss_flags=Counter()
    timings=[]
    for key,deal in deals.items():
        end=deal['end']
        if not end:
            continue
        rows=[t for _,t in sorted(deal['turns'].items()) if 'actual' in t]
        estimate=(end.get('outcome') or {}).get('result')
        marked=marks.get(key)
        result=marked or estimate
        reading=end.get('settlement') or {}
        ocr=(end.get('outcome') or {}).get('source')=='settlement_ocr'
        source='人工确认' if marked else '结算识别' if ocr else '系统推测' if estimate else '未知'
        if source=='结算识别' and result=='win':
            totals['识别胜']+=1
        role=combined(ROLES.get(t.get('seat')) for t in rows)
        level=combined(LEVELS.get(t.get('level')) for t in rows)
        profile=combined(t.get('profile') or (t.get('analysis') or {}).get('profile') for t in rows)
        bids=' / '.join(f'{low}→{score}' for low,score in deal['bids'])
        count=Counter()
        for t in rows:
            a=t.get('analysis') or {}
            hand,left,right=t.get('cards') or ('','','')
            sizes=(t.get('used_counts') or (None,None))[1] or (None,None)
            scores=dict(t.get('scores') or [])
            actual,final=t.get('actual'),t.get('final')
            risky=bool(t.get('issue') or t.get('gaps') or t.get('incomplete') or t.get('extra_turns') or t.get('transition_conflict')
                       or t.get('bottom_conflict') or t.get('source')=='conflict' or t.get('reliable') is False)
            # A forced pass cannot distinguish a good policy from a bad one.
            choice=(t.get('legal') or len(scores))>1 and not risky
            comparable=choice and t.get('matched') is not None and (t.get('response_ms') or 0)>=0
            reason=t.get('decision_reason')
            if t.get('inference_ms') is not None:
                timings.append(t['inference_ms'])
            tags=[]
            for label,flag in [('待核对',risky),
                               ('缺少出牌记录',reason=='missing_history' or t.get('gaps')),
                               ('牌序冲突',t.get('transition_conflict') or reason=='invalid_transition'),
                               ('底牌冲突',t.get('bottom_conflict')),
                               ('底牌更新',t.get('bottom_updated')),
                               ('补记出牌',t.get('extra_turns') or t.get('recovered') or t.get('repaired')),
                               ('推理未完成',reason=='inference_pending'),
                               ('推理失败',reason=='inference_error'),('无实出',not actual),('无建议',not final),
                               ('推演中断',a.get('event')=='cancel'),('推演分歧',a.get('disagreement')),
                               ('建议出现较晚',(t.get('response_ms') or 0)<0),
                               ('建议与实出不同',comparable and not t['matched']),
                               ('有替代路线',t.get('loss_alternative'))]:
                if flag:
                    tags.append(label)
                    count[label]+=1
            count['可比较']+=comparable
            count['有选择']+=choice
            count['有选择但无建议']+=choice and not final
            if choice and not final:
                status={'cancel':'推演中断','search_error':'推演异常'}.get(a.get('event'),'其他')
                missing[LEVELS.get(t.get('level'),'档位未知'),status,a.get('reason') or '未记录原因']+=1
            if risky:
                issues[(t.get('issue') or '其他异常').split(' · ')[0]]+=1
            count['轮次']+=1
            count['已识别实出']+=bool(actual)
            count['已显示建议']+=bool(final)
            count['已改用推演']+=bool(a.get('adopted'))
            turns.append([key,t['turn'],t.get('decision_time'),ROLES.get(t.get('seat')),RESULTS[result],source,
                '、'.join(tags),hand,left,right,*sizes,t.get('bottom'),t.get('bombs'),t.get('target'),
                t.get('legal'),t.get('initial'),t.get('quick'),a.get('comparison'),final,actual,
                t.get('source'),yes(t.get('matched')),yes(comparable),t.get('decision_reason'),t.get('issue'),
                yes(t.get('reliable')),t.get('model'),LEVELS.get(t.get('level')),t.get('profile') or a.get('profile'),
                t.get('clock_used'),t.get('suggestion_seconds'),t.get('quick_ms'),t.get('suggestion_ms'),
                t.get('hand_change_ms'),t.get('response_ms'),a.get('event'),a.get('reason'),a.get('elapsed_ms'),
                a.get('trials'),a.get('resnet_move'),yes(a.get('disagreement')),yes(a.get('adopted')),
                ','.join(a.get('adoption_blockers') or []),scores.get(final),scores.get(actual),
                a.get('gain'),a.get('margin'),t.get('loss_alternative'),t.get('response_status'),
                t.get('elapsed_ms'),t.get('reason'),yes(t.get('transition_conflict')),t.get('repaired'),
                t.get('preview_ms'),dict(a.get('exit_risk') or []).get(final),
                '组合计数' if a.get('exit_basis')=='uniform_splits' else '推演分牌' if a.get('exit_risk') else '',
                yes(a.get('clock_missing')),a.get('check_trials'),a.get('check_net'),
                yes(a.get('terminal') or a.get('finish_sample')),t.get('inference_ms')])
        totals.update(count)
        totals[source]+=1
        if marked=='loss':
            for label in ('缺少出牌记录','牌序冲突','底牌冲突','推理未完成','推理失败',
                          '建议出现较晚','建议与实出不同','有替代路线'):
                if count[label]:
                    loss_flags[label]+=1
        if marked:
            totals[marked]+=1
            for group,value in [('身份',role),('思考强度',level),('策略',profile),
                    ('记录质量','有待核对回合' if count['待核对'] else '未发现异常'),
                    ('叫分策略',deal.get('bid_policy') or '未记录'),
                    ('初评模型',combined(t.get('model_version') for t in rows)),
                    ('改用推演','有改牌' if count['已改用推演'] else '无改牌'),
                    ('推演','有中断' if count['推演中断'] else '未记录中断'),
                    ('建议与实出','无法比较' if not count['可比较'] else
                     '出现不一致' if count['建议与实出不同'] else '可比较回合均一致')]:
                groups[group,value][marked]+=1
        games.append([key,end.get('version'),deal['start'],end.get('time'),end.get('reason'),role,
            level,profile,deal.get('bid_hand'),bids,RESULTS[result],source,RESULTS[estimate],
            (end.get('outcome') or {}).get('source'),len(rows),count['待核对'],count['可比较'],
            count['建议与实出不同'],count['无建议'],count['无实出'],count['推演中断'],
            count['推演分歧'],count['已改用推演'],reading.get('score'),reading.get('multiplier'),
            '冲突' if reading.get('conflict') else reading.get('confidence') or reading.get('error')])
    archive.writestr('牌局汇总.csv',csv_bytes(
        '局号 版本 首条记录 结束时间 结束原因 身份 思考强度 策略 叫分手牌 最低分→建议分 我方结果 结果来源 原推测 推测依据 '
        '回合 待核对 可比较 与建议不同 无建议 无实出 推演中断 推演分歧 改用推演 识别得分 识别倍数 结算识别状态',games))
    archive.writestr('回合明细.csv',csv_bytes(
        '局号 轮次 决策时间 身份 我方结果 结果来源 复盘标签 手牌 左家牌面 右家牌面 左余 右余 底牌 已出炸弹 跟牌目标 合法动作数 '
        '首次初评 最新初评 推演比较 最终建议 识别实出 实出依据 是否一致 纳入一致率 决策原因 牌面问题 余牌可靠 识牌模型 思考强度 策略 '
        '决策剩余秒 建议剩余秒 初评ms 建议出现ms 手牌变化ms 变化距建议ms 推演状态 推演原因 推演ms 样本组数 ResNet建议 '
        '推演分歧 改用推演 未采纳原因 建议原评分 实出原评分 推演增益 误差余量 替代路线首手 显示状态 '
        '回合ms 回合结束原因 后续牌序冲突 修复出牌 初评预览ms 建议被对手直接走完风险 风险依据 '
        '启动时缺倒计时 换策略复核组数 复核候选净胜 模拟至终局 后台决策ms',turns))

    def rate(wins,n):
        return f'{wins}/{n}（{wins/n:.1%}）' if n else '暂无可用样本'

    lines=['JJAdvisor 胜率分析','',
           f"结束记录 {len(games)} 条，人工确认 {totals['人工确认']}，仅推测 {totals['系统推测']}，未知 {totals['未知']}，结算识别 {totals['结算识别']}。",
           f"结算识别胜率（未人工确认）  {rate(totals['识别胜'],totals['结算识别'])}",
           f"确认胜率  {rate(totals['win'],totals['人工确认'])}",
           '确认胜率和分组只统计人工确认的局。重置、重发和断连也可能产生结束记录。各分组仅供比较，不能证明因果关系。']
    for (group,value),counts in sorted(groups.items()):
        lines.append(f"{group} · {value}  {rate(counts['win'],sum(counts.values()))}")
    lines.extend(['','全部结束记录的回合检查',
        f"共 {len(turns)} 轮，有建议 {totals['已显示建议']}，识别到实出 {totals['已识别实出']}，待核对 {totals['待核对']}。",
        f"有多个选项且记录无明显异常 {totals['有选择']} 轮，其中未显示建议 {totals['有选择但无建议']} 轮。",
        f"建议与实出一致率  {rate(totals['可比较']-totals['建议与实出不同'],totals['可比较'])}",
        '一致率只比较上述有选择、建议和实出均已知且未发现建议晚于手牌变化的回合。实出由牌面推断。',
        f"末次推演中断 {totals['推演中断']} 轮，推演分歧 {totals['推演分歧']} 轮，改用推演 {totals['已改用推演']} 轮。"])
    lines.extend(['','实战输入与响应',
        f"缺少出牌记录 {totals['缺少出牌记录']} 轮，牌序冲突 {totals['牌序冲突']} 轮，补记出牌 {totals['补记出牌']} 轮。",
        f"底牌更新 {totals['底牌更新']} 轮，底牌冲突 {totals['底牌冲突']} 轮。",
        f"推理未完成 {totals['推理未完成']} 轮，推理失败 {totals['推理失败']} 轮。"])
    if timings:
        timings.sort()
        n=len(timings)
        lines.append(f'纯模型后台决策 {n} 轮，中位数 {median(timings):g} ms，95% 在 {timings[ceil(n*.95)-1]} ms 内完成。')
    if totals['loss']:
        lines.extend(['',f"人工确认负局排查（共 {totals['loss']} 局，同局可有多项，不能据此认定输牌原因）"])
        lines.extend(f'{label}  {n} 局' for label,n in loss_flags.most_common())
        if not loss_flags:
            lines.append('未发现上述异常或分歧。')
    for (level,status,reason),n in missing.most_common(5):
        lines.append(f'有选择但无建议 · {level} · {status} · {reason}  {n} 轮')
    for issue,n in issues.most_common(5):
        lines.append(f'待核对 · {issue}  {n} 轮')
    lines.extend(['', '复盘顺序',
        '先在回合明细中筛选「待核对」，检查识牌、余牌和断连。再核对「无建议」时的倒计时与推演中断。',
        '筛选人工确认的负局，按身份查看「推演分歧」「建议与实出不同」「有替代路线」，用局号和轮次回查原始评分及路线。',
        '评分差不等于胜率差。比较策略时应保持身份、初始手牌和时间预算可比。',
        '',f'未结束的记录仅保留在原始日志中。跳过无法解析的日志行 {skipped} 条。'])
    if not any(n.startswith('operations.txt') for n in archive.namelist()):
        lines.append('本次没有可用的操作文本，仅包含牌局日志和分析。')
    archive.writestr('胜率分析.txt','\r\n'.join(lines).encode('utf-8-sig'))
