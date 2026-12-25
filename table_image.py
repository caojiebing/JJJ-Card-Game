"""Map a JJ client image to the coordinate system used by the readers."""
import cv2
import numpy as np


def _content_span(lines,margin):
    n=lines.shape[1]
    sample=lines[:,margin:n-margin:max(1,n//80)]
    if np.all(np.ptp(sample[[0,-1]],axis=1).max(axis=1)>12):
        return 0,len(lines)
    active=np.flatnonzero(np.ptp(sample,axis=1).max(axis=1)>12)
    if not len(active):
        return 0,len(lines)
    start,end=int(active[0]),int(active[-1])+1
    return (start if start>=4 else 0,end if len(lines)-end>=4 else len(lines))


def sidebar_end(content):
    """Locate the neutral scrollbar immediately before the colored 16:9 table."""
    h,w=content.shape[:2]
    if w<500 or h<300:
        return 0
    rows=content[h//8:7*h//8:max(1,h//80)]
    neutral=(np.ptp(rows,axis=2)<14) & (rows.min(axis=2)>135)
    strip=neutral.mean(axis=0)>.88
    # The sidebar can contain text and images. Only its trailing edge is uniform.
    run=max(3,w//600)
    edges=np.flatnonzero(strip[:-1] & ~strip[1:])+1
    for x in reversed(edges):
        if x<run or not strip[x-run:x].all():
            continue
        if x<w*.04 or not .52*w < w-x <= h*1.81:
            continue
        if strip[-run:].all() or neutral[:,x:x+run].mean()>.25:
            continue
        return int(x)
    return 0


def prepare_table(image):
    h,w=image.shape[:2]
    edge=sidebar_end(image) if h<w*.60 else 0
    if edge and .55<=h/(w-edge)<=.69:
        image=image[:,edge:]
        # Exclude the title bar and its separator before scaling, including
        # fractional DPI layouts where the table is a few pixels short of 16:9.
        height=round(image.shape[1]*9/16)
        colored=np.ptp(image[:,::16],axis=2)>10
        active=np.flatnonzero(colored.mean(axis=1)>.25)
        end=h
        while end>h-4 and np.ptp(image[end-1,::16])<30:
            end-=1
        if len(active) and abs(end-active[0]-height)<=5:
            image=image[active[0]:end]
        else:
            image=image[-height:]
        if image.shape[:2]!=(789,1400):
            image=cv2.resize(image,(1400,789))
            # Restore contrast lost to the client's scaling on the card rows.
            for area in (image[134:344,260:1150],image[-300:]):
                cv2.addWeighted(area,2,cv2.GaussianBlur(area,(5,5),1),-1,0,dst=area)

    # Only remove side gutters in pairs. The bottom edge anchors all readers.
    h,w=image.shape[:2]
    x,right=_content_span(image.transpose(1,0,2),h//4)
    if not x or right==w or right-x<w*.55:
        x,right=0,w
    # The middle of the footer can be flat even when both corners have icons.
    start,bottom=_content_span(image[:,x:right],(right-x)//50)
    top=h-bottom if start>=h-bottom else 0
    if bottom>=h*.6 and bottom*1400>=(right-x)*745:
        image=image[top:bottom,x:right]
    table=table_pixels(image)
    if len(table)>=745:
        # Correct global dimming only when even the highlights are muted.
        # A locally shaded hand (e.g. auto-play) must stay shaded.
        peak=int(table[::6,::6].max())
        if 155<=peak<225:
            table=cv2.convertScaleAbs(table,alpha=255/peak)
    return table


def table_pixels(image):
    h,w=image.shape[:2]
    if w==1400:
        return image[-789:]
    height=round(h*1400/w)
    if height<745:
        return image[:0]
    return cv2.resize(image,(1400,height))[-789:]
