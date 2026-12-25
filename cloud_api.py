"""Shared HTTPS transport for the optional cloud adviser. Never log payloads or keys."""
import http.client
import json
import re
import socket
import ssl
from contextlib import closing
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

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


def _connect(host,timeout):
    # Try the local system proxy before sending any credentials or payload.
    start=perf_counter()
    try:
        proxy=urlsplit(getproxies().get('https',''))
        if (proxy.scheme=='http' and proxy.hostname in ('localhost','127.0.0.1','::1')
                and not proxy.username and not proxy_bypass(host)):
            conn=http.client.HTTPSConnection(proxy.hostname,proxy.port or 80,
                                             timeout=min(timeout/2,3))
            try:
                conn.set_tunnel(host,443)
                conn.connect()
                conn.sock.settimeout(max(.05,timeout-(perf_counter()-start)))
                return conn
            except (OSError,http.client.HTTPException):
                conn.close()
                raise
    except ssl.SSLError:
        raise
    except (ValueError,OSError,http.client.HTTPException):
        # A stopped local proxy should not break direct access.
        pass
    return http.client.HTTPSConnection(host,timeout=max(.05,timeout-(perf_counter()-start)))


def _completion(provider,workspace,key,messages,timeout):
    host,path,model=endpoint(provider,workspace)
    payload=dict(model=model,messages=messages,
                 temperature=0,max_tokens=64,response_format={'type':'json_object'})
    if provider=='bailian':
        payload['enable_thinking']=False
    start=perf_counter()
    with closing(_connect(host,timeout)) as conn:
        conn.request('POST',path,json.dumps(payload,ensure_ascii=False).encode(),
                     {'Content-Type':'application/json','Authorization':'Bearer '+key})
        response=conn.getresponse()
        if response.status!=200:
            error=ConnectionError(response.status,'HTTP')
            if response.status in (403,429):
                try:
                    detail=json.loads(response.read(8192))
                    error.code=detail.get('error',detail).get('code')
                except (ValueError,AttributeError):
                    pass
            raise error
        body=json.loads(response.read(65536))
    choice=json.loads(body['choices'][0]['message']['content'])
    name=re.sub('[^a-zA-Z0-9_./:-]','',str(body.get('model',model)))[:90]
    return choice,name,perf_counter()-start


def ask(provider,workspace,key,data,timeout=8):
    messages=[dict(role='system',content=PROMPT),
              dict(role='user',content=json.dumps(data,ensure_ascii=False))]
    choice,name,elapsed=_completion(provider,workspace,key,messages,timeout)
    idx=choice.get('id')
    if type(idx) is not int or idx not in data['合法动作']:
        raise ValueError('动作无效')
    return data['合法动作'][idx],name,elapsed


def probe(config):
    """Verify the configured chat model without sending any game data."""
    messages=[dict(role='user',content='仅返回 JSON 对象 {"id":1}')]
    try:
        reply,_,elapsed=_completion(*config,messages,timeout=8)
        if type(reply.get('id')) is not int or reply['id']!=1:
            raise ValueError
        return True,f'模型可用 · {elapsed:.2f} 秒'
    except TimeoutError:
        return False,'请求超时，请检查网络或稍后重试'
    except socket.gaierror:
        return False,'域名解析失败，请检查网络和空间 ID'
    except ssl.SSLError:
        return False,'TLS 连接失败，请检查证书和系统时间'
    except ConnectionError as exc:
        if exc.strerror!='HTTP':
            return False,f'连接中断 {getattr(exc,"winerror",None) or exc.errno or ""}，请检查代理'
        status=exc.errno
        reason={400:'请核对模型和请求参数',401:'请核对 API Key 和地域',
                402:'余额不足，请检查账户',403:'请检查模型权限和业务空间',
                404:'请核对模型和空间 ID',429:'请求受限，请检查限流和额度'
                }.get(status,'服务异常，请稍后重试' if status>=500 else '请求被拒绝')
        code=str(getattr(exc,'code','')).lower()
        if 'arrearage' in code or 'insufficient_balance' in code:
            reason='账户欠费或余额不足'
        elif 'quotaexhausted' in code or 'insufficient_quota' in code:
            reason='可用额度已耗尽'
        return False,f'HTTP {status} · {reason}'
    except OSError as exc:
        code=getattr(exc,'winerror',None) or exc.errno
        if code in (10013,5,13):
            return False,f'联网被拒绝 {code}，请检查防火墙'
        return False,f'网络错误 {code or type(exc).__name__}，请检查代理'
    except http.client.HTTPException as exc:
        return False,f'HTTP 响应异常 · {type(exc).__name__}'
    except (ValueError,TypeError,KeyError,IndexError,AttributeError):
        return False,'服务已响应，模型返回格式不符'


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
