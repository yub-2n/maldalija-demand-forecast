import json, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
V2 = HERE.parent   # 비전2 폴더
DATA = V2 / 'data' / 'mvtec_screws_v1.1'
lab=json.load(open(DATA / 'mvtec_screws.json', encoding='utf-8'))
kits=pd.read_csv(V2 / 'image_kits.csv',encoding='utf-8-sig')
det=pd.read_csv(V2 / 'results' / 'frcnn' / 'frcnn_detections.csv',encoding='utf-8-sig')
img_id={i['file_name']:i['id'] for i in lab['images']}
anns={}
for a in lab['annotations']: anns.setdefault(a['image_id'],[]).append(a)
def nms(b,s,thr):
    o=np.argsort(-s);keep=[]
    while len(o):
        i=o[0];keep.append(i)
        if len(o)==1:break
        r=o[1:]
        xx1=np.maximum(b[i,0],b[r,0]);yy1=np.maximum(b[i,1],b[r,1]);xx2=np.minimum(b[i,2],b[r,2]);yy2=np.minimum(b[i,3],b[r,3])
        inter=np.clip(xx2-xx1,0,None)*np.clip(yy2-yy1,0,None)
        a=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
        iou=inter/(a[i]+a[r]-inter)
        o=r[iou<=thr]
    return keep
def model_boxes(fn,thr=0.85,iou=0.8):
    d=det[det.file_name==fn]
    if iou<1.0:
        k=nms(d[['x1','y1','x2','y2']].values,d.score.values,iou); d=d.iloc[k]
    return d[d.score>=thr]
