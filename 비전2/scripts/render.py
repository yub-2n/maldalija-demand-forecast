import math, numpy as np
from common import *
from PIL import Image, ImageDraw, ImageFont

# 한글 글꼴 (보통, 굵게, 글꼴 번호): 리눅스 / 윈도우 / 맥 순서로 있는 것을 씀
FONTS = [('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 1),
         ('C:/Windows/Fonts/malgun.ttf', 'C:/Windows/Fonts/malgunbd.ttf', 0),
         ('/System/Library/Fonts/AppleSDGothicNeo.ttc', '/System/Library/Fonts/AppleSDGothicNeo.ttc', 0)]
def F(s, b=False):
    for reg, bold, i in FONTS:
        for path in ((bold, reg) if b else (reg,)):
            if Path(path).exists(): return ImageFont.truetype(path, s, index=i)
    raise SystemExit('한글 글꼴을 못 찾음: render.py의 FONTS에 글꼴 경로를 넣기')

TEST_BLOCK = {'screws_280.png', 'screws_281.png', 'screws_282.png'}
COL = [(255, 120, 0), (0, 150, 255)]  # focus type A, B
GRAY = (235, 235, 235)

def corners(b):
    r, c, w, h, phi = b
    u = np.array([math.cos(phi), -math.sin(phi)]); v = np.array([math.sin(phi), math.cos(phi)])
    ctr = np.array([c, r])
    return [ctr + sw*w/2*u + sh*h/2*v for sw, sh in [(-1,-1),(1,-1),(1,1),(-1,1)]]

def load(fn):
    if not ALLOW_TEST: assert fn not in TEST_BLOCK and kits[kits.file_name == fn].split.iloc[0] != 'test', fn
    return Image.open(DATA / 'images' / fn).convert('RGB')

def dashed(d, p1, p2, fill, width, dash=14):
    x1, y1 = p1; x2, y2 = p2; L = math.hypot(x2-x1, y2-y1); n = max(1, int(L // dash))
    for i in range(0, n, 2):
        a, b = i/n, min(1, (i+1)/n)
        d.line([(x1+(x2-x1)*a, y1+(y2-y1)*a), (x1+(x2-x1)*b, y1+(y2-y1)*b)], fill=fill, width=width)

import cv2
def crop_obj(im, b, size=(230, 170), pad=14):
    r, c0, w, h, phi = b
    M = cv2.getRotationMatrix2D((c0, r), -math.degrees(phi), 1.0)
    arr = cv2.warpAffine(np.asarray(im), M, (im.width, im.height), borderValue=(40, 40, 40))
    x0, y0 = int(c0 - w/2 - pad), int(r - h/2 - pad); x1, y1 = int(c0 + w/2 + pad), int(r + h/2 + pad)
    c = Image.fromarray(arr[max(0, y0):y1, max(0, x0):x1])
    c.thumbnail(size)
    out = Image.new('RGB', size, (40, 40, 40)); out.paste(c, ((size[0]-c.width)//2, (size[1]-c.height)//2))
    return out

def crop_xyxy(im, r, size=(230, 170), pad=12):
    c = im.crop((int(max(0, r.x1-pad)), int(max(0, r.y1-pad)), int(min(im.width, r.x2+pad)), int(min(im.height, r.y2+pad))))
    c.thumbnail(size)
    out = Image.new('RGB', size, (40, 40, 40)); out.paste(c, ((size[0]-c.width)//2, (size[1]-c.height)//2))
    return out

def label_anns(fn):
    return anns[img_id[fn]]

ALLOW_TEST = False
def render(cand, focus, kind, ref_fn, extra_ref='screws_176.png', out=None, mthr=0.85, note=None):
    fn = cand + '.png'; row = kits[kits.file_name == fn].iloc[0]
    kit_row = kits[(kits.kit == row.kit) & (kits.dist_to_kit == 0)].iloc[0]
    im = load(fn); S = 0.625  # 1920x1440 -> 1200x900
    big = im.resize((int(im.width*S), int(im.height*S)), Image.LANCZOS)
    d = ImageDraw.Draw(big)
    la = label_anns(fn); mb = model_boxes(fn, mthr, 0.8)
    # non-focus label boxes (thin)
    for a in la:
        t = a['category_id']
        if t in focus: continue
        p = [tuple(q*S) for q in corners(a['bbox'])]
        d.polygon(p, outline=GRAY, width=1)
        cx = sum(q[0] for q in p)/4; cy = sum(q[1] for q in p)/4
        d.rectangle([cx-11, cy-11, cx+11, cy+11], fill=(60,60,60)); d.text((cx-(9 if t>9 else 5), cy-13), f'{t}', fill='white', font=F(16, True))
    # focus: label solid, model dashed
    for j, t in enumerate(focus):
        for a in la:
            if a['category_id'] != t: continue
            p = [tuple(q*S) for q in corners(a['bbox'])]
            d.polygon(p, outline=COL[j], width=4)
            cx = sum(q[0] for q in p)/4; cy = min(q[1] for q in p)
            d.rectangle([cx-30, cy-26, cx+30, cy-2], fill=COL[j]); d.text((cx-26, cy-27), f'라벨 {t}', fill='white', font=F(16, True))
        for _, r in mb[mb.label == t].iterrows():
            x1, y1, x2, y2 = r.x1*S, r.y1*S, r.x2*S, r.y2*S
            for e in [((x1,y1),(x2,y1)),((x2,y1),(x2,y2)),((x2,y2),(x1,y2)),((x1,y2),(x1,y1))]:
                dashed(d, *e, fill=COL[j], width=3)
            d.rectangle([x1, y2+2, x1+66, y2+26], fill=(30,30,30)); d.text((x1+3, y2+1), f'모델 {t}', fill=COL[j], font=F(16, True))

    W = 1200 + 500 + 30; H = 120 + 900 + 30 + 240 + 30
    canvas = Image.new('RGB', (W, H), 'white'); cd = ImageDraw.Draw(canvas)
    title = f'{cand}  ({row.split})  ·  {row.kit}  ·  {kind}'
    cd.text((15, 10), title, fill='black', font=F(30, True))
    cd.text((15, 56), f'굵은 실선 = 라벨 박스(확인 대상 종류)   점선 = 모델 박스(확신도 {mthr} 이상, 겹침 0.8)   흰 숫자 = 나머지 종류 라벨', fill=(70,70,70), font=F(18))
    cd.text((15, 84), note or '판정 기준: 적힌 종류만 세기 → "라벨 맞음 / 라벨 의심 / 모르겠음"', fill=(150,40,0) if note else (70,70,70), font=F(18, bool(note)))
    canvas.paste(big, (15, 120))
    # right panel: table + reference crops
    X = 1230; Y = 120
    cd.text((X, Y), '종류별 개수', fill='black', font=F(22, True)); Y += 36
    cd.text((X, Y), '종류      라벨   키트   모델', fill=(60,60,60), font=F(20)); Y += 30
    for j, t in enumerate(focus):
        nl = sum(a['category_id'] == t for a in la); nk = int(kit_row['t%02d' % t]); nm = int((mb.label == t).sum())
        cd.rectangle([X, Y+6, X+16, Y+22], fill=COL[j])
        cd.text((X+22, Y), f'type_{t:03d}   {nl}       {nk}       {nm}', fill='black', font=F(20, True)); Y += 32
    Y += 14
    cd.text((X, Y), '참고: 같은 종류의 정상 예시', fill='black', font=F(22, True)); Y += 34
    refs = [ref_fn] if ref_fn == extra_ref else [ref_fn, extra_ref]
    for j, t in enumerate(focus):
        cd.text((X, Y), f'type_{t:03d}', fill=COL[j], font=F(20, True)); Y += 28
        xx = X; got = 0
        for rf in refs:
            ri = load(rf)
            for a in label_anns(rf):
                if a['category_id'] == t and got < 2:
                    canvas.paste(crop_obj(ri, a['bbox'], (230, 150)), (xx, Y)); cd.text((xx+4, Y+2), rf[7:10], fill='white', font=F(14)); xx += 240; got += 1
        Y += 160
    # bottom strip: crops of focus objects in candidate (label) + model
    Y = 120 + 900 + 20
    cd.text((15, Y), '이 사진의 해당 물체 확대 — 실선: 라벨 기준(모델은 뭐라 했나) / 점선: 모델만 이 종류로 본 물체', fill='black', font=F(22, True)); Y += 34
    xx = 15
    def aabb(b):
        p = np.array(corners(b)); return (*p.min(0), *p.max(0))
    def iou(A, B):
        ix = max(0, min(A[2], B[2]) - max(A[0], B[0])); iy = max(0, min(A[3], B[3]) - max(A[1], B[1])); I = ix*iy
        return I / ((A[2]-A[0])*(A[3]-A[1]) + (B[2]-B[0])*(B[3]-B[1]) - I + 1e-9)
    mlist = [(r, (r.x1, r.y1, r.x2, r.y2)) for _, r in mb.iterrows()]
    used = set()
    for j, t in enumerate(focus):
        for a in la:
            if a['category_id'] != t or xx > W - 240: continue
            A = aabb(a['bbox']); best = max(mlist, key=lambda m: iou(A, m[1]), default=None)
            if best is not None and iou(A, best[1]) > 0.3:
                used.add(best[0].name); mtxt = f'모델: {int(best[0].label)} ({best[0].score:.2f})'
            else: mtxt = '모델: 못 찾음'
            canvas.paste(crop_obj(im, a['bbox']), (xx, Y)); cd.rectangle([xx, Y, xx+230, Y+170], outline=COL[j], width=4)
            cd.rectangle([xx+4, Y+4, xx+226, Y+28], fill=(30,30,30)); cd.text((xx+8, Y+3), f'라벨 {t}  →  {mtxt}', fill=COL[j], font=F(16, True)); xx += 240
    for j, t in enumerate(focus):
        for r, B in mlist:
            if r.label != t or r.name in used or xx > W - 240: continue
            bl = max(la, key=lambda a: iou(aabb(a['bbox']), B)); lt = bl['category_id'] if iou(aabb(bl['bbox']), B) > 0.3 else None
            canvas.paste(crop_xyxy(im, r), (xx, Y))
            for e in [((xx,Y),(xx+230,Y)),((xx+230,Y),(xx+230,Y+170)),((xx+230,Y+170),(xx,Y+170)),((xx,Y+170),(xx,Y))]:
                dashed(cd, *e, fill=COL[j], width=4)
            cd.rectangle([xx+4, Y+4, xx+226, Y+28], fill=(30,30,30)); cd.text((xx+8, Y+3), f'모델 {t} ({r.score:.2f}) ← 라벨: {lt if lt else "없음"}', fill=COL[j], font=F(16, True)); xx += 240
    if xx == 15:
        cd.text((15, Y+60), '이 종류로 라벨된 물체도, 모델 박스도 없음 → 사진 전체에서 이 종류가 숨어 있는지(겹침·가장자리) 확인', fill=(150,60,0), font=F(22, True))
    out = Path(out or HERE / 'out' / f'{cand}.png'); out.parent.mkdir(exist_ok=True)
    canvas.save(out)
    return canvas

if __name__ == '__main__':
    render('screws_176', [1, 2], 'TEST', 'screws_176.png', out=HERE / 'out' / '_check176.png')
