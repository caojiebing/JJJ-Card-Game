"""Run without sending credentials, images or requests to a server."""
from pathlib import Path
import tempfile
import json
import time
from unittest.mock import patch
from concurrent.futures import Future
import bailian as api
import advisor as a


def reply(idx):
    return {'choices':[{'message':{'content':json.dumps({'id':idx})}}],
            'usage':{'prompt_tokens':1500,'completion_tokens':100}}


def verify():
    c=dict(api.DEFAULT,key='synthetic-only',mode='智能')
    api.save(c)
    assert api.load()==c and b'synthetic-only' not in (api.HOME/'bailian.json').read_bytes()
    old=api.HOME/'bailian.json'
    old.write_text(json.dumps(dict(json.loads(old.read_text()),workspace='123')))
    assert api.load()==c
    plan={}
    a.suggest(a.cards('33445789TJJQKA22X'),[],[],1,plan=plan,resnet=True)
    assert not api.options(plan,'本地') and not api.options(plan,'智能')
    choices=api.options(plan,'双模型')
    assert 2<=len(choices)<=5 and set(choices)<=set(api.options(plan,'云端'))
    assert not api.options({},'云端')
    with patch('http.client.HTTPSConnection') as connection:
        response=connection.return_value.getresponse.return_value
        response.status=200
        response.read.return_value=json.dumps(reply(1)).encode()
        move,_,u=api.decide(c,plan['state'],choices)
        assert move==choices[1] and abs(u[2]-.00147)<1e-9
        assert connection.call_args.args[0]=='dashscope.aliyuncs.com'
        assert api.BASE_URL=='https://dashscope.aliyuncs.com/compatible-mode/v1'
        assert abs(api.estimate('qwen3.6-flash',1500,100)-.00252)<1e-9
        for model in api.RATES:
            req=json.loads(api.payload(dict(c,model=model),{},choices))
            assert req['model']==model and not req.get('enable_thinking')
            assert api.estimate(model,1500,100)>0
        args=connection.return_value.request.call_args.args
        assert args[1]=='/compatible-mode/v1/chat/completions'
        assert b'synthetic-only' not in args[2] and not json.loads(args[2])['enable_thinking']
        response.status=401
        assert api.decide(c,{},choices)[0] is None
    for idx in [-1,100,True,'0',None]:
        with patch.object(api,'call',return_value=reply(idx)):
            assert api.decide(c,{},choices)[0] is None
    with patch.object(api,'call',side_effect=TimeoutError):
        assert api.decide(c,{},choices)[0] is None
    root=a.tk.Tk()
    root.withdraw()
    with patch.object(a.Window,'scan'):
        app=a.Window(root)
    cloud=app.cloud
    with patch('bailian.call',return_value=reply(1)) as mock:
        app.role.current(1)
        app.fields[0].set('47TQK2')
        app.manual()
        cloud.ready=0
        cloud.poll()
        cloud.pending[0].result(timeout=2)
        cloud.poll()
        assert cloud.answer==cloud.local and cloud.calls==1 and '备选' in cloud.note.get()
        for _ in range(4):
            cloud.show(cloud.active,'local')
            cloud.poll()
        assert mock.call_count==1
        old=Future()
        cloud.pending=(old,cloud.generation,time.monotonic()+2,None)
        app.fields[0].set('3456')
        app.result.set('next')
        old.set_result(('2','1 ms',None))
        cloud.poll()
        assert app.result.get()=='next'
        cloud.show(plan,'local')
        cloud.sent=True
        late=Future()
        cloud.pending=(late,cloud.generation,time.monotonic()-1,None)
        cloud.poll()
        late.set_result(('3','1 ms',None))
        cloud.poll()
        assert app.result.get()=='local'
        cloud.cancel()
        cloud.settings()
        dialog=cloud.dialog
        dialog.withdraw()
        buttons={child.cget('text'):child for child in dialog.winfo_children()[0].winfo_children()
                 if isinstance(child,a.ttk.Button)}
        buttons['测试连接'].invoke()
        cloud.pending[0].result(timeout=2)
        assert mock.call_args.args[0]['timeout']==10000 and cloud.config['timeout']==2500
        cloud.poll()
        assert cloud.billed==2
        buttons['清除密钥'].invoke()
        assert api.load()['mode']=='本地' and not api.load()['key']
        cloud.settings()
        cloud.dialog.withdraw()
        fields=cloud.dialog.winfo_children()[0].winfo_children()
        assert not any('空间' in str(x.cget('text')) for x in fields if isinstance(x,a.ttk.Label))
        assert next(x for x in fields if isinstance(x,a.ttk.Combobox)).get()=='智能'
        next(x for x in fields if isinstance(x,a.ttk.Entry) and x.cget('show')).insert(0,'synthetic-only')
        next(x for x in fields if isinstance(x,a.ttk.Button) and x.cget('text')=='保存并启用').invoke()
        assert api.load()==c
    app.pool.shutdown()
    root.destroy()
    print('Offline cloud checks OK')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp, patch.object(api,'HOME',Path(tmp)):
        verify()
