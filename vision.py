import ctypes as ct
from ctypes import wintypes as wt
import cv2
import numpy as np
from engine import DATA
from table_image import table_pixels

with np.load(DATA/'glyphs.npz') as f:
    ranks = [k[0] for k in f.files]
    masks = np.stack(list(f.values())).astype(np.float32)/255
cv2.setNumThreads(1)

def identify(mask, red):
    a = cv2.resize(mask,(32,48),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    scores = 2*(masks*a).sum((1,2))/((masks*masks).sum((1,2))+(a*a).sum())
    k = int(scores.argmax())
    r = ranks[k]
    if scores[k]<.71:
        return '?'
    if r=='W':
        return 'D' if red else 'X'
    return r

def row(area, mine):
    if mine:
        # 托管遮罩和滑选时，牌背由白色变暗。按列恢复亮度。
        white=area[70:145,:,1].max(axis=0).astype(np.float32)
        gain=np.where((white>75)&(white<160),218/np.maximum(white,1),1)
        area=np.clip(area*gain[None,:,None],0,255).astype(np.uint8)
    green = area[:,:,1]
    mask = (green<140).astype(np.uint8)*255
    boxes = sorted(cv2.connectedComponentsWithStats(mask)[2][1:].tolist())
    found = []
    for x,y,w,h,n in boxes:
        if not ((43<=h<=70 if mine else 28<=h<=44) and .19<w/h<1.1):
            continue
        if y<5 or x<2 or x+w>=area.shape[1]-1 or y+h>=len(area)-1:
            continue
        if not mine and y>42:
            continue  # Skip suits and card artwork below the rank.
        # The serif of 1 can extend under 0, so their bounding boxes overlap.
        # Merge before testing the white margin around the whole rank.
        if w/h<.45:
            for xx,yy,ww,hh,_ in boxes:
                if (x+w-h*.15<=xx<x+w+h*.2 and abs(yy-y)<h*.15
                        and abs(hh-h)<h*.16 and .38<ww/h<.7 and .62<(xx+ww-x)/h<1):
                    w=xx+ww-x
                    break
        # Require a bright card surrounding the rank, including the top margin.
        if np.mean(green[y-5:y-1,x:x+w]>165)<.75:
            continue
        if np.mean(green[y:y+h,x-2:x]>165)<.68 or np.mean(green[y:y+h,x+w:x+w+2]>165)<.68:
            continue
        if found and x<found[-1][0]+found[-1][2]:
            continue
        patch=mask[y:y+h,x:x+w]
        red=np.mean(area[y:y+h,x:x+w,2][patch>0])>115
        r=identify(patch,red)
        if r in 'DX' and mine:
            continue
        found.append((x,y,w,r))
    for x,y,w,h,n in boxes:
        if not (21<=h<=35 and y<95 if mine else 10<=h<=21 and y<38):
            continue
        if y<5 or not .55<w/h<1.1 or np.mean(green[y-5:y-1,x:x+w]>165)<.8:
            continue
        if not any(abs(xx-x)<h*.4 and h<yy-y<h*1.45 and .7<hh/h<1.3
                   for xx,yy,ww,hh,_ in boxes):
            continue
        patch=mask[y:y+h,x:x+w]
        red=np.mean(area[y:y+h,x:x+w,2][patch>0])>115
        if identify(patch,red) in 'DXJ':
            found.append((x,y,w,'D' if red else 'X'))
    return ''.join(b[3] for b in sorted(found))

def read(image):
    a=table_pixels(image)
    if len(a)<745:
        return '','',''
    b,g,r=cv2.split(a[638:707,600:800].astype(np.int16))
    if np.mean((b>185)&(b-r>65)&(b>g))>.35:
        raise ValueError('托管中，手牌被遮挡')
    hand=row(a[-294:-113],True)
    if not hand:
        return '','',''
    return hand,row(a[157:320,275:700],False),row(a[157:320,700:1125],False)

def landlord(image):
    # JJ classic table: the landlord wears a red cap, both farmers have grey hair.
    a=table_pixels(image)
    if len(a)<745:
        return -1
    hats=[]
    cap_centers=[]
    grey_hair=[]
    crimson=[]
    jackets=[]
    for seat,(x,y) in enumerate([(90,399),(133,119),(1155,119)]):
        b,g,r=cv2.split(a[y:y+65,x:x+100].astype(np.int16))
        red=(r>160)&(r-g>95)&(r-b>65)
        hats.append(np.count_nonzero(red))
        grey_hair.append(np.count_nonzero((r>155)&(g>150)&(b>145)&(abs(r-b)<38)))
        # Before bidding a dark profile picture may be surrounded by sunset.
        # Opponent caps must also have a red jacket underneath.
        jacket=True
        if seat:
            jb,jg,jr=cv2.split(a[y+65:y+135,x:x+100].astype(np.int16))
            jacket=np.count_nonzero((jr>145)&(jg<90)&(jr-jb>60)&(jr-jg>95))>500
        crimson.append(np.count_nonzero((red & (g<95))[:,15:85]) if jacket else 0)
        if seat:
            jackets.append(np.count_nonzero((jr>145)&(jg<90)&(jr-jb>60)&(jr-jg>95)))
        # Sunset buildings beside a farmer can look red. The cap itself
        # has a darker crimson center, unlike the orange skyline.
        cap_centers.append(np.count_nonzero((red & (g<85) & (b>g+5))[:,15:90]))
    # Confirm the two farmer avatars independently of the cap's blue tint.
    # The red coat extends below the skyline even while the cap is animated.
    if max(jackets)>1500 and min(jackets)<400 and grey_hair[0]>900:
        return 1+int(np.argmax(jackets))
    candidates=[i for i in range(3) if grey_hair[i]<500 and crimson[i]>450
                and all(grey_hair[j]>950 for j in range(3) if j!=i)]
    if len(candidates)==1:
        return candidates[0]
    if sorted(hats)[-2]>=500:
        seat=int(np.argmax(cap_centers))
        if hats[seat]>850 and cap_centers[seat]>400 and sorted(cap_centers)[-2]<250:
            return seat
    seat=int(np.argmax(hats))
    return seat if sorted(hats)[-2]<500 and hats[seat]>850 and cap_centers[seat]>200 else -1

BID_STATES={('gold','gold'):'bid1',('grey','gold'):'bid2',('grey','grey'):'bid3'}


def shifted_bid_row(a):
    """Locate four aligned auction buttons when text or scaling hides a probe."""
    # Coordinates relative to the bottom also cover a clipped title bar.
    band=a[-426:-230,95:1305].astype(np.int16)
    b,g,r=cv2.split(band)
    red=(r>135)&(r-g>80)&(r-b>80)&(g<100)
    if np.count_nonzero(red[:,:340])<1500:
        return
    gold=(r>145)&(g>75)&(r-g>16)&(g-b>34)&(r-b>88)&~red
    low=np.minimum(np.minimum(b,g),r)
    high=np.maximum(np.maximum(b,g),r)
    grey=(low>60)&(high<228)&(high-low<23)
    # Red and gold can overlap near orange edges. Count only distinct
    # components of the right size, with a substantial solid interior.
    boxes=[]
    for color,mask in (('red',red),('gold',gold),('grey',grey)):
        solid=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,11),np.uint8))
        for x,y,w,h,n in cv2.connectedComponentsWithStats(solid)[2][1:]:
            if 105<=w<=255 and 35<=h<=118 and n>.50*w*h and mask[y:y+h,x:x+w].mean()>.38:
                boxes.append((x+w/2,y+h/2,w,h,color))
    boxes.sort()
    if len(boxes)!=4 or boxes[0][4]!='red' or boxes[-1][4]!='gold':
        return
    xs,ys,widths,heights,colors=zip(*boxes)
    spacing=np.diff(xs)
    if (min(spacing)<185 or max(spacing)>310 or np.ptp(spacing)>32
            or np.ptp(ys)>14 or np.ptp(widths)>65 or np.ptp(heights)>30):
        return
    return BID_STATES.get(colors[1:3])


def turn_state(image):
    """Match the local countdown and button row, independent of card animations."""
    a=table_pixels(image)
    if len(a)<745:
        return 'wait'
    def button(x):
        b,g,r=np.median(a[440:488,x:x+30],axis=(0,1))
        if r>160 and 65<g<r-25 and r-b>120:
            return 'gold'
        if r>195 and max(b,g)<65:
            return 'red'
        if g>135 and g-r>45:
            return 'green'
        if min(b,g,r)>65 and max(b,g,r)-min(b,g,r)<15:
            return 'grey'
        return ''
    # The four call-score buttons overlap the forced-pass countdown.
    # A grey lower bid has already been ruled out by another player.
    blue,green,red=np.median(a[440:482,225:255],axis=(0,1))
    if red>145 and max(blue,green)<60 and button(1000)=='gold':
        offers=(button(492),button(754))
        if offers in BID_STATES:
            return BID_STATES[offers]
    shifted=shifted_bid_row(a)
    if shifted:
        return shifted
    if button(534) not in ('gold','red'):
        # The centered teal replay button with white text belongs to settlement.
        replay=a[-142:-71,575:826].astype(np.int16)
        b,g,r=cv2.split(replay)
        if np.mean((g-r>65)&(g>130)&(b>100))>.52 and np.mean(replay.min(axis=2)>175)>.07:
            return 'settled'
        return 'wait'
    if button(285) in ('grey','gold') and button(930) in ('grey','green') and button(650) in ('gold','grey'):
        return 'play'
    if not button(285) and not button(930) and button(650)=='gold':
        return 'forced'
    return 'wait'

user=ct.windll.user32
gdi=ct.windll.gdi32
for func in [user.FindWindowW,user.GetDC,gdi.CreateCompatibleDC,gdi.CreateCompatibleBitmap,gdi.SelectObject]:
    func.restype=ct.c_void_p

def visible_table(hwnd,w,h):
    from PIL import ImageGrab
    pt=wt.POINT()
    if not user.ClientToScreen(hwnd,ct.byref(pt)):
        raise ValueError('无法定位游戏')
    region=(pt.x,pt.y,pt.x+w,pt.y+h)
    image=np.array(ImageGrab.grab(region,all_screens=True))[:,:,::-1]
    if user.GetForegroundWindow()!=hwnd.value:
        raise ValueError('请将游戏切到前台')
    return image


def capture(window_only=False):
    # Use physical client coordinates across monitors with different DPI.
    set_dpi=getattr(user,'SetThreadDpiAwarenessContext',None)
    if not set_dpi:
        return _capture(window_only)
    set_dpi.restype=ct.c_void_p
    previous=set_dpi(ct.c_void_p(-4))
    try:
        return _capture(window_only)
    finally:
        if previous:
            set_dpi(ct.c_void_p(previous))


def _capture(window_only):
    hwnd=wt.HWND(user.FindWindowW(None,'JJ斗地主'))
    if not hwnd.value or user.IsIconic(hwnd):
        raise ValueError('等待打开 JJ斗地主')
    rect=wt.RECT()
    user.GetClientRect(hwnd,ct.byref(rect))
    w,h=rect.right,rect.bottom
    if w<500 or h<300 or w*h>20000000:
        raise ValueError('请放大游戏窗口')
    if not window_only and user.GetForegroundWindow()==hwnd.value:
        return visible_table(hwnd,w,h)
    dc=wt.HDC(user.GetDC(hwnd))
    buf=wt.HDC(gdi.CreateCompatibleDC(dc))
    bmp=wt.HBITMAP(gdi.CreateCompatibleBitmap(dc,w,h))
    old=ct.c_void_p(gdi.SelectObject(buf,bmp))
    try:
        img=np.empty((h,w,4),np.uint8)
        if (not user.PrintWindow(hwnd,buf,3)
                or gdi.GetBitmapBits(bmp,img.nbytes,ct.c_void_p(img.ctypes.data))!=img.nbytes
                or np.std(img[h//3::12,::12,1])<5):
            if window_only:
                raise ValueError('窗口抓取失败，请关闭采集')
            if user.GetForegroundWindow()!=hwnd.value:
                raise ValueError('请将游戏切到前台')
            return visible_table(hwnd,w,h)
        return img[:,:,:3]
    finally:
        gdi.SelectObject(buf,old)
        gdi.DeleteObject(bmp)
        gdi.DeleteDC(buf)
        user.ReleaseDC(hwnd,dc)



# Masks of the 2–15 second turn clock, normalized to the 1400px table.
with np.load(DATA/'turn_clock.npz') as clock:
    clock_masks=clock['digits']
    # A single 1 uses the same centered glyph as either digit of 11.
    one=np.zeros_like(clock_masks[0])
    one[:,14:28]=clock_masks[9,:,8:22]
    clock_masks=np.concatenate(([one],clock_masks))


def _digit_shape(mask):
    x,y,w,h=cv2.boundingRect(mask)
    return cv2.resize(mask[y:y+h,x:x+w].astype(np.float32),(18,30),interpolation=cv2.INTER_AREA)


# The zero comes from 10. Keep the original whole-clock templates for 1–15.
_digits=np.stack([_digit_shape(clock_masks[9,:,20:])]+[_digit_shape(m) for m in clock_masks[:9]])


def _read_digits(tile):
    # Match isolated glyphs so that 25 cannot be read as a cropped 5.
    boxes=sorted((x,y,w,h) for x,y,w,h,n in cv2.connectedComponentsWithStats(tile)[2][1:].tolist()
                 if 24<=h<=37 and 6<=w<=24 and 70<=n<=535 and 0<y<len(tile)-h)
    if len(boxes) not in (1,2):
        return None
    x,y,w,h=boxes[0]
    if len(boxes)==2:
        a,b,c,d=boxes[1]
        if abs(y-b)>4 or abs(h-d)>4 or not 0<=a-x-w<=14:
            return None
    value=0
    for x,y,w,h in boxes:
        glyph=_digit_shape(tile[y:y+h,x:x+w])
        scores=2*(_digits*glyph).sum(axis=(1,2))/((_digits**2).sum(axis=(1,2))+(glyph**2).sum())
        rank=int(scores.argmax())
        if (scores[rank]<.82 or scores[rank]-np.partition(scores,-2)[-2]<.035
                or (rank==1)!=(w/h<.46) or (not value and not rank)):
            return None
        value=value*10+rank
    return value if 1<=value<=30 else None


def turn_seconds(table):
    if len(table)<745:
        return None
    green=table[440:490,532:596,1]
    # Normalize locally: the rest of the table can be bright during a dim clock animation.
    peak=float(np.percentile(green,98))
    if peak<100:
        return None
    tile=(green>min(180,peak*.74)).astype(np.uint8)
    wide=(table[434:496,522:606,1]>min(180,peak*.74)).astype(np.uint8)
    digits=_read_digits((table[434:496,522:606,1]>peak*.86).astype(np.uint8)) or _read_digits(wide)
    if digits and digits>15:
        return digits
    return _clock_value(tile) or _clock_value(wide,.88,.05) or digits


def _clock_value(tile,threshold=.84,margin=.035):
    scores=[cv2.matchTemplate(tile,m,cv2.TM_CCORR_NORMED).max() for m in clock_masks]
    best=int(np.argmax(scores))
    if scores[best]>=threshold and scores[best]-sorted(scores)[-2]>margin:
        return best+1
    return None


def bottom_cards(table):
    """Read the three public cards only. The neighboring counter is never read."""
    if len(table)<745:
        return ''
    fixed=_bottom_tiles(table)
    if fixed:
        return fixed
    # Window scaling can move all three indices together. Only accept a
    # complete, aligned row of rank glyphs in the public card strip.
    strip=table[7:64,330:482,1]
    peak=np.percentile(strip,95)
    if peak<135:
        return ''
    mask=(strip<peak*.64).astype(np.uint8)
    boxes=sorted((x,y,w,h) for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
                 if 10<=w<=24 and 20<=h<=29 and n>=65 and 0<y<len(strip)-h and 0<x<strip.shape[1]-w)
    if len(boxes)!=3 or max(y for x,y,w,h in boxes)-min(y for x,y,w,h in boxes)>3:
        return ''
    centers=[x+w/2 for x,y,w,h in boxes]
    if not all(38<=gap<=49 for gap in np.diff(centers)):
        return ''
    ranks=''.join(identify(mask[y:y+h,x:x+w]*255,False) for x,y,w,h in boxes)
    return '' if any(r in '?DX' for r in ranks) else ranks


def _bottom_tiles(table):
    result=''
    for x in (352,396,439):
        tile=table[22:50,x+1:x+26,1]
        lo,hi=int(tile.min()),int(tile.max())
        if hi-lo<48:
            return ''
        mask=(tile<(lo+hi)/2).astype(np.uint8)*255
        a,b,w,h=cv2.boundingRect(mask)
        if not (8<=w<=23 and 20<=h<=28):
            return ''
        rank=identify(mask[b:b+h,a:a+w],False)
        # The small vertical joker artwork is ambiguous in this crop.
        if rank in '?DX':
            return ''
        result+=rank
    return result
