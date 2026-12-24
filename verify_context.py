"""Context regressions from 17:45:01. No user recording needed."""
import numpy as np
from unittest.mock import patch
from advisor import Advisor
from engine import cards, suggest, scores

# Same current hand and table, different observed lead and pass sequences.
hand=cards('2AAQQJJ843KK555')
def decision(opening,new_lead):
    history=[tuple(map(cards,opening)),([],[],cards(new_lead))]
    with patch('engine.scores',wraps=scores) as model:
        move=suggest(hand,cards('Q'),cards('T'),2,history)
        obs=model.call_args.args[1]
        return move,obs['z_batch'][0]
first,z1=decision('345','8')
second,z2=decision('678','5')
assert z1.shape==(5,162) and not np.array_equal(z1,z2)
assert (first,second)==('不出','K'),(first,second)

app=Advisor()
def see(hand,left='',right='',state='play',sizes=None):
    frame=((hand,left,right),1,state)
    app.update(frame,remaining=sizes)
    return app.update(frame,remaining=sizes)

# 229.5: the UI still shows the old lead after the player plays a straight.
see('2JJJT99876654444','T9876',sizes=(13,17))
see('2JJ96654444','T9876',state='forced',sizes=(13,17))
see('2JJ96654444',state='wait',sizes=(13,17))
see('2JJ96654444',sizes=(13,17))
assert app.history==[([],cards('T9876'),cards('JT987'))]
# 264.5 through 270.5: button animation while the same bomb is visible.
app.reset()
see('JJ664444','3333','X','forced',(7,14))
see('JJ664444','3333','X','wait',(7,14))
see('JJ664444','3333','X','play',(7,14))
assert not app.history
see('JJ664444','','','wait',(7,14))
see('JJ664444','QQ','','play',(5,14))
assert app.history==[(cards('X'),cards('3333'),[])]
# A right play fades. Require both an observation and matching seat counts.
app.reset()
see('3344556',sizes=(17,17))
see('334455','', '7','wait',(17,16))
see('334455','8','','play',(16,16))
assert app.last[2]==cards('7') and app.history[-1][2]==cards('6')
assert app.update((('','',''),-1,'wait'))=='等待发牌'
assert not app.history and app.last is None
print('Context OK',first,second)
