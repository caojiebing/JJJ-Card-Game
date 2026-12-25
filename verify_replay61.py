"""Run after replay61.py <recording> 5. Labels refer to the wood-table clip."""
import json
from pathlib import Path
from counter import CardCounter
from advisor import Advisor

expected = {
    0.2: ('XAKKQQQJTT9765543','','44433','play',32),
    7: ('XAKKJ9765543','','','play',32),
    25: ('XAKK976554','','88','wait',28),
    28: ('XAKK976554','AA','88','forced',26),
    31: ('XAKK976554','3','','play',25),
    52: ('XAKK97655','','D','forced',19),
    55: ('XAKK97655','','JT98765','wait',12),
    57: ('XAKK97655','QJT9876','','wait',5),
    61: ('XAKK97655','5','','play',4),
    67: ('AKK97655','','','play',4),
    73: ('AKK97655','','','play',4),
    76: ('AKK97655','','','play',4),
    79: ('AKK976','','','wait',4),
    80: ('AKK976','22','','wait',2),
    81.6: ('AKK976','6','','wait',1),
}
counter=CardCounter()
advisor=Advisor()
checked=set()
for t,(values,seat,state),bar,_,_ in json.loads(Path('build/video61.json').read_text('utf8')):
    frame=(tuple(values),seat,state)
    counter.update(frame,tuple(bar) if bar else None)
    message=advisor.update(frame)
    if t in expected:
        print(t,message,sum(counter.counts))
        assert seat==2 and (*values,state,sum(counter.counts))==expected[t],t
        if state=='play':
            assert message.startswith('出 ') or message=='建议过牌'
        if state=='forced':
            assert message=='要不起'
        if t==61:
            assert [len(m) for m in advisor.history[-1]]==[7,7,0]
        checked.add(t)
    if t==82:
        assert not values[0] and counter.counts is None
        checked.add(t)
assert checked==set(expected)|{82}
