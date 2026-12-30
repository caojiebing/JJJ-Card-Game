"""Read only explicit result banners and labelled personal settlement values."""
import asyncio
import re
import cv2
import numpy as np
from table_image import table_pixels


def parse(lines):
    results=set()
    scores=set()
    multiples=set()
    for line,centered in lines:
        text=re.sub(r'\s+','',line).translate(str.maketrans('：＋－，',':+-,'))
        if centered:
            banner=text.strip('!！。~')
            if banner in ('胜利','你赢了','您赢了','本局胜利','恭喜获胜','获胜'):
                results.add('win')
            elif banner in ('失败','你输了','您输了','本局失败','惜败','落败'):
                results.add('loss')
        score=re.fullmatch(r'(?:我的得分|我方得分|本局得分|本局输赢):?([+一−-]\d{1,9})',text)
        if score:
            scores.add(int(score[1].replace('一','-').replace('−','-')))
        multiple=re.fullmatch(r'(?:总倍数|本局倍数|我的倍数):?[x×]?([1-9]\d{0,6})倍?',text)
        if multiple:
            multiples.add(int(multiple[1]))
    if len(scores)>1 or len(results)>1:
        return {'conflict':True}
    banner_seen=bool(results)
    data={}
    if len(scores)==1:
        data['score']=scores.pop()
        if data['score']:
            results.add('win' if data['score']>0 else 'loss')
    if len(multiples)==1:
        data['multiplier']=multiples.pop()
    if len(results)==1:
        data.update(result=results.pop(),confidence='文字与得分一致' if data.get('score') and
                    banner_seen else '单项识别')
    elif results:
        data['conflict']=True
    return data


async def _read(image):
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter
    reader=OcrEngine.try_create_from_language(Language('zh-CN'))
    if reader is None:
        return {'error':'missing_zh_cn'}
    h,w=image.shape[:2]
    with DataWriter() as writer:
        writer.write_bytes(cv2.cvtColor(image,cv2.COLOR_BGR2BGRA).tobytes())
        with SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(),BitmapPixelFormat.BGRA8,w,h) as bitmap:
            report=await reader.recognize_async(bitmap)
    lines=[]
    previous=None
    for line in report.lines:
        boxes=[word.bounding_rect for word in line.words]
        if boxes:
            x=min(b.x for b in boxes)
            end=max(b.x+b.width for b in boxes)
            y=sum(b.y+b.height/2 for b in boxes)/len(boxes)
            height=max(b.height for b in boxes)
            text=line.text
            # Windows OCR sometimes splits a labelled signed number at the colon.
            if previous and 0<=x-previous[0]<1.5*height and abs(y-previous[1])<height*.4:
                if lines[-1][0].rstrip().endswith(('：',':')):
                    text=lines.pop()[0]+text
            previous=end,y
            lines.append((text,.30*w<(x+end)/2<.70*w and y<.48*h))
    return parse(lines)


def recognize(image):
    try:
        return asyncio.run(_read(table_pixels(image)))
    except Exception as error:
        # Missing language packs or projection modules must not stop scanning.
        return {'error':type(error).__name__}


def self_test():
    return recognize(np.zeros((789,1400,3),dtype=np.uint8))=={}
