"""Offline regression for the 1029 px JJ window, using the supplied screenshot."""
import sys
from unittest.mock import patch
import cv2
import numpy as np
import advisor as a
import bailian

image=a.screenshot_table(cv2.imdecode(np.fromfile(sys.argv[1],np.uint8),cv2.IMREAD_COLOR))
assert image.shape[:2]==(622,1029)
root=a.tk.Tk()
root.withdraw()
with patch.object(a,'capture',return_value=image), patch.object(bailian,'load',return_value=bailian.DEFAULT.copy()), patch.object(bailian,'call') as request:
    app=a.Window(root)
    for _ in range(3):
        frame,bar,_,_,sizes=app.job.result(timeout=5)
        assert frame==(('DX22AAKJTT6','','9'),0,'wait'),frame
        assert sizes==(17,16) and sum(bar)==33
        app.scan()
    print(app.result.get(),app.status.get(),app.count.get())
    assert app.result.get()=='等待你的回合' and app.counter.counts==bar
    test=(frame[0],0,'play')
    for _ in range(2):
        app.apply(test,bar,sizes)
    print('Synthetic play turn:',app.result.get())
    assert app.session.plan and not request.called
    app.pool.shutdown()
root.destroy()
