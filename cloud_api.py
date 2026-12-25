"""Shared HTTPS transport for the optional cloud adviser. Never log payloads or keys."""
import http.client
import json
import re
from contextlib import closing
from time import perf_counter

PROMPT=('你是三人经典斗地主选手。目标是己方先出完，任一农民走完即农民赢。'
        '出牌顺序为我、右家、左家循环。历史每行依次为右、左、我，空串表示过或未出。'
        'T为10，X小王，D大王。结合控牌、完整牌型、队友配合与对手剩余张数选一个合法动作。'
        '仅返回JSON对象 {"id":整数}，id为合法动作的编号。')


def endpoint(provider,workspace):
    if provider=='free':
        return 'openrouter.ai','/api/v1/chat/completions','openrouter/free'
    if provider!='bailian' or not re.fullmatch('[a-zA-Z0-9-]{0,63}',workspace):
        raise ValueError('业务空间 ID 无效')
    host=workspace+'.cn-beijing.maas.aliyuncs.com' if workspace else 'dashscope.aliyuncs.com'
    return host,'/compatible-mode/v1/chat/completions','qwen3.5-flash'


def ask(provider,workspace,key,data,timeout=8):
    host,path,model=endpoint(provider,workspace)
    payload=dict(model=model,messages=[dict(role='system',content=PROMPT),
                 dict(role='user',content=json.dumps(data,ensure_ascii=False))],
                 temperature=0,max_tokens=64,response_format={'type':'json_object'})
    if provider=='bailian':
        payload['enable_thinking']=False
    start=perf_counter()
    with closing(http.client.HTTPSConnection(host,timeout=timeout)) as conn:
        conn.request('POST',path,json.dumps(payload,ensure_ascii=False).encode(),
                     {'Content-Type':'application/json','Authorization':'Bearer '+key})
        response=conn.getresponse()
        if response.status!=200:
            raise ConnectionError(response.status,'HTTP')
        body=json.loads(response.read(65536))
    choice=json.loads(body['choices'][0]['message']['content'])
    idx=choice.get('id')
    if type(idx) is not int or idx not in data['合法动作']:
        raise ValueError('动作无效')
    name=re.sub('[^a-zA-Z0-9_./:-]','',str(body.get('model',model)))[:90]
    return data['合法动作'][idx],name,perf_counter()-start




def live_choice(config,data,stop,timeout):
    """A worker returns only a validated action or a safe diagnostic."""
    if stop.is_set():
        return None,'已取消'
    try:
        move,_,elapsed=ask(*config,data,timeout=timeout)
        if stop.is_set() or elapsed>timeout:
            return None,'响应超时'
        return move,f'{elapsed:.2f} 秒'
    except TimeoutError:
        return None,'响应超时'
    except ConnectionError as exc:
        if exc.strerror=='HTTP':
            return None,f'HTTP {exc.errno}'
        return None,'连接失败'
    except (OSError,http.client.HTTPException):
        return None,'连接失败'
    except (KeyError,TypeError,IndexError,AttributeError,ValueError):
        return None,'响应无效'


def live_data(plan,bottom):
    from engine import show
    info,seat,_,sizes,_,_=plan
    seq=info.card_play_action_seq
    history=[[show(m) for m in seq[i:i+3]] for i in range(0,len(seq)-2,3)]
    return dict(地主=('我','左','右')[seat],手牌=show(info.player_hand_cards),底牌=show(bottom),
                历史=history,左出=show(seq[-1]),右出=show(seq[-2]),左剩=sizes[0],右剩=sizes[1],
                合法动作={i:show(m) or '不出' for i,m in enumerate(info.legal_actions)})
