"""Bailian Beijing only. Windows DPAPI protects credentials at rest."""
import base64
import ctypes as ct
import http.client
import json
import os
from pathlib import Path
import re
import socket
import ssl
import time

MODES=('本地','云端','双模型','智能')
RATES={'qwen3.8-flash':(.8,2.7),'qwen4-max':(10,30),'qwen4-35b-a3b':(.4,2.4),
       'qwen3.8-max':(12,36),'qwen3.7-plus':(2,8),'qwen3.7-flash':(.2,.8),
       'qwen3.6-flash':(1.2,7.2),'qwen3.6-plus':(2,12),'qwen-max':(2.4,9.6)}
DEFAULT=dict(mode='本地',model='qwen3.8-flash',timeout=2500,key='')
HOST='dashscope.aliyuncs.com'
BASE_PATH='/compatible-mode/v1'
BASE_URL='https://'+HOST+BASE_PATH


def estimate(model,a,b):
    x,y=RATES[model]
    if model=='qwen3.7-flash' and a>32768:
        x,y=(.6,2.4) if a<=262144 else (1.2,4.8)
    if model=='qwen3.7-plus' and a>262144:
        x,y=6,24
    return (a*x+b*y)/1e6
HOME=Path(os.environ['LOCALAPPDATA'])/'JJAdvisor'
SYSTEM="""你是经典三人斗地主策略助手。轮转顺序是我、右家、左家。目标是本方获胜。
结合历史出牌和过牌估计余牌分布，不假定知道对方底牌。优先能走完、配合队友、阻止对手收尾，
考虑保留控制牌和整手牌型。只能从给定选项中选一项，编号从0开始。只返回JSON对象 {"id":整数}。"""


class Blob(ct.Structure):
    _fields_=[('size',ct.c_uint32),('ptr',ct.c_void_p)]


def crypt(data,encrypt):
    buf=ct.create_string_buffer(data)
    src=Blob(len(data),ct.addressof(buf))
    dst=Blob()
    api=ct.windll.crypt32
    fn=api.CryptProtectData if encrypt else api.CryptUnprotectData
    if not fn(ct.byref(src),None,None,None,None,1,ct.byref(dst)):
        raise OSError('Windows 密钥保护失败')
    try:
        return ct.string_at(dst.ptr,dst.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(dst.ptr))


def validate(c):
    if c['mode'] not in MODES or c['model'] not in RATES:
        raise ValueError('请选择支持的模式与模型')
    if type(c['timeout']) is not int or not 500<=c['timeout']<=15000:
        raise ValueError('超时范围为 500 到 15000 毫秒')
    if c['key'] and not re.fullmatch('[!-~]{8,512}',c['key']):
        raise ValueError('请检查 API Key 格式')
    if c['mode']!='本地' and not c['key']:
        raise ValueError('请先填写百炼 API Key')


def save(c):
    validate(c)
    safe={k:c[k] for k in DEFAULT}
    if safe['key']:
        safe['key']=base64.b64encode(crypt(c['key'].encode(),True)).decode()
    HOME.mkdir(parents=True,exist_ok=True)
    tmp=HOME/'bailian.tmp'
    tmp.write_text(json.dumps(safe),encoding='utf8')
    tmp.replace(HOME/'bailian.json')


def load():
    path=HOME/'bailian.json'
    if not path.is_file():
        return DEFAULT.copy()
    saved=json.loads(path.read_text(encoding='utf8'))
    c={k:saved[k] for k in DEFAULT}
    if c['key']:
        c['key']=crypt(base64.b64decode(c['key']),False).decode()
    validate(c)
    return c


def options(plan,mode):
    if not plan or mode=='本地' or (mode=='智能' and not plan['critical']):
        return []
    if mode=='云端':
        return plan['choices']
    return plan['ranked'][:5] if len(plan['ranked'])>1 else []


def payload(c,state,choices):
    question={**state,'选项':dict(enumerate(choices))}
    if c['mode'] in ('双模型','智能'):
        question['提示']='选项按本地模型和规则综合推荐顺序排列，判断是否需要调整。'
    body={'model':c['model'],'messages':[{'role':'system','content':SYSTEM},
          {'role':'user','content':json.dumps(question,ensure_ascii=False)}],
          'response_format':{'type':'json_object'},'max_tokens':32,'temperature':0.1}
    if c['model']!='qwen-max':
        body['enable_thinking']=False
    return json.dumps(body,ensure_ascii=False).encode()


def call(c,state,choices):
    validate(c)
    conn=http.client.HTTPSConnection(HOST,timeout=c['timeout']/1000)
    try:
        conn.request('POST',BASE_PATH+'/chat/completions',payload(c,state,choices),
                     {'Authorization':'Bearer '+c['key'],'Content-Type':'application/json'})
        response=conn.getresponse()
        if response.status!=200:
            raise ValueError({401:'密钥无效',403:'权限不足',429:'限流或额度不足',
                              404:'模型或地址不可用',400:'请求参数不受支持'}.get(
                                  response.status,'HTTP '+str(response.status)))
        return json.loads(response.read(131072))
    finally:
        conn.close()


def decide(c,state,choices):
    start=time.monotonic()
    usage=None
    try:
        data=call(c,state,choices)
        u=data.get('usage') or {}
        a,b=u.get('prompt_tokens'),u.get('completion_tokens')
        if all(type(n) is int and n>=0 for n in (a,b)):
            usage=(a,b,estimate(c['model'],a,b))
        answer=json.loads(data['choices'][0]['message']['content'])
        idx=answer['id']
        if type(idx) is not int or not 0<=idx<len(choices):
            raise IndexError
        elapsed=round((time.monotonic()-start)*1000)
        if elapsed>c['timeout']:
            raise TimeoutError
        return choices[idx],f'{elapsed} ms',usage
    except (TimeoutError,socket.timeout):
        reason='超时'
    except socket.gaierror:
        reason='域名解析失败，请检查 DNS'
    except ssl.SSLCertVerificationError:
        reason='证书验证失败，请检查系统时间和代理'
    except ssl.SSLError:
        reason='TLS 连接失败，请检查代理或网络'
    except (ConnectionError,http.client.HTTPException):
        reason='连接中断，请检查网络或代理'
    except OSError as error:
        reason=f'网络错误 {error.errno or ""}'
    except (json.JSONDecodeError,KeyError,IndexError,TypeError,AttributeError):
        reason='返回无效'
    except ValueError as error:
        reason=str(error) if type(error) is ValueError else '请求失败'
    return None,reason,usage
