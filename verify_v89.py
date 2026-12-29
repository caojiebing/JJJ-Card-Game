"""Offline connection checks with a real Tk event loop and mocked HTTPS."""
import json
from pathlib import Path
import socket
import ssl
from tempfile import TemporaryDirectory
import tkinter as tk
from unittest.mock import patch

import advisor
import cloud_api


def transport():
    config=('bailian','ws-test','mock-secret')
    with patch('cloud_api.getproxies',return_value={}),patch('cloud_api.http.client.HTTPSConnection') as connect:
        conn=connect.return_value
        response=conn.getresponse.return_value
        response.status=200
        response.read.return_value=json.dumps({'choices':[{'message':{'content':'{"id":1}'}}]}).encode()
        assert cloud_api.probe(config)[0]
        assert connect.call_args.args[0]=='ws-test.cn-beijing.maas.aliyuncs.com'
        method,path,body,headers=conn.request.call_args.args
        assert method=='POST' and path=='/compatible-mode/v1/chat/completions'
        assert headers['Authorization']=='Bearer mock-secret'
        payload=json.loads(body)
        assert payload['model']=='qwen3.5-flash' and payload['enable_thinking'] is False
        assert len(payload['messages'])==1 and '手牌' not in str(payload) and b'mock-secret' not in body
        for bad in ('{}','{"id":true}','not-json'):
            response.read.return_value=json.dumps({'choices':[{'message':{'content':bad}}]}).encode()
            assert '格式不符' in cloud_api.probe(config)[1]
        for status,code,hint in [(401,'','Key'),(403,'','权限'),(429,'','限流'),
                                 (403,'Arrearage','欠费'),(429,'QuotaExhausted','耗尽'),
                                 (404,'','空间'),(503,'','服务异常')]:
            response.status=status
            response.read.return_value=json.dumps({'error':{'code':code,'message':'mock-secret'}}).encode()
            ok,msg=cloud_api.probe(config)
            assert not ok and hint in msg and 'mock-secret' not in msg,msg
        for error,hint in [(socket.gaierror(),'解析'),(ssl.SSLError(),'TLS'),(TimeoutError(),'超时')]:
            conn.request.side_effect=error
            assert hint in cloud_api.probe(config)[1]
        conn.request.side_effect=OSError(10013,'mock-secret')
        assert '10013' in cloud_api.probe(config)[1]
    with patch('cloud_api.getproxies',return_value={'https':'http://127.0.0.1:7897'}),patch(
            'cloud_api.proxy_bypass',return_value=False),patch('cloud_api.http.client.HTTPSConnection') as connect:
        conn=connect.return_value
        conn.getresponse.return_value.status=401
        assert '401' in cloud_api.probe(('bailian','','invalid'))[1]
        conn.set_tunnel.assert_called_once_with('dashscope.aliyuncs.com',443)
        assert conn.request.call_args.args[1]=='/compatible-mode/v1/chat/completions'
        conn.connect.side_effect=ConnectionRefusedError()
        conn.request.reset_mock()
        assert '401' in cloud_api.probe(('bailian','','invalid'))[1]
        assert connect.call_args.args[0]=='dashscope.aliyuncs.com'
        conn.request.assert_called_once()


def window():
    with TemporaryDirectory() as tmp,patch('advisor.SAMPLE_DIR',Path(tmp)/'s'),patch('advisor.Window.scan'):
        root=tk.Tk()
        root.withdraw()
        app=advisor.Window(root)
        try:
            app.open_tab(3)
            root.update_idletasks()
            page=app.model.master.master
            assert str(page)==app.tabs.select()
            assert all(row.winfo_reqwidth()<=app.tabs.winfo_reqwidth() for row in page.winfo_children())
            assert not hasattr(app,'cloud_key') and not hasattr(app,'test_button')
            assert app.model.get() and app.train_button.winfo_manager() and app.review_button.winfo_manager()
            app.collect_box.invoke()
            assert '本地采集中' in root.title()
            app.collect_box.invoke()
            assert root.title().startswith('出牌助手 V') and '本地采集中' not in root.title()
            size=(root.winfo_reqwidth(),root.winfo_reqheight())
            for i in (0,1,2,3):
                app.open_tab(i)
                root.update_idletasks()
                assert size==(root.winfo_reqwidth(),root.winfo_reqheight())
        finally:
            root.destroy()
            app.pool.shutdown()


if __name__=='__main__':
    transport()
    window()
    print('Settings OK')
