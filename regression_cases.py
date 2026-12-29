"""Deduplicate playable pre-turn observations from locally estimated losses."""
import json
from pathlib import Path
import engine
from loss_replay import eligible


def archive(rows,path):
    path=Path(path)
    seen=set(path.read_text(encoding='utf8').splitlines()) if path.exists() else set()
    added=0
    for row in rows:
        if not eligible(row):
            continue
        item={k:row.get(k) for k in ('cards','seat','history','bottom','used_counts','actual')}
        try:
            plan=engine.replay_plan(item)
        except (ValueError,KeyError,TypeError,IndexError):
            continue
        if not plan or item['actual'] not in [engine.show(m) or '不出' for m in plan[0].legal_actions]:
            continue
        line=json.dumps(item,ensure_ascii=False,sort_keys=True,separators=(',',':'))
        if line in seen:
            continue
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('a',encoding='utf8') as out:
            print(line,file=out)
        seen.add(line)
        added+=1
    return added


def import_losses(source,target):
    added=0
    with Path(source).open(encoding='utf8') as src:
        for raw in src:
            if '"deal_end"' not in raw:
                continue
            try:
                event=json.loads(raw)
            except ValueError:
                continue
            if event.get('event')=='deal_end' and (event.get('outcome') or {}).get('result')=='loss':
                added+=archive(event.get('review') or [],target)
    return added


if __name__=='__main__':
    import sys
    print('new cases',import_losses(sys.argv[1],sys.argv[2]))
