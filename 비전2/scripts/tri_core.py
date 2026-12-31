# 3구간 판정 핵심 코드 (노트북에 그대로 들어감)
import numpy as np, pandas as pd

TYPES = list(range(1, 14))

def nms_agnostic(boxes, scores, iou_thr):
    """종류 무시 NMS. 겹침(IoU)이 iou_thr 보다 크면 확신도 낮은 상자를 버림. iou_thr>=1.0이면 안 함."""
    if iou_thr >= 1.0 or len(boxes) == 0:
        return np.arange(len(boxes))
    order = np.argsort(-scores, kind='stable'); keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i = order[0]; keep.append(i)
        rest = order[1:]
        if len(rest) == 0: break
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[rest] - inter)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=int)

def after_nms(det, iou_thr):
    """사진마다 NMS를 한 뒤 남은 상자(종류, 확신도)만 돌려줌."""
    out = []
    for fn, d in det.groupby('file_name', sort=True):
        k = nms_agnostic(d[['x1', 'y1', 'x2', 'y2']].to_numpy(), d['score'].to_numpy(), iou_thr)
        out.append(d.iloc[k][['file_name', 'label', 'score']])
    return pd.concat(out, ignore_index=True)

def count_matrix(kept, files, lo, hi):
    """종류별 확실한 개수 C(확신도>=hi)와 애매한 개수 U(lo<=확신도<hi). 모양 (사진수, 13)."""
    idx = {f: i for i, f in enumerate(files)}
    C = np.zeros((len(files), 13), int); U = np.zeros((len(files), 13), int)
    r = kept['file_name'].map(idx).to_numpy(); t = kept['label'].to_numpy() - 1; s = kept['score'].to_numpy()
    m = s >= hi; np.add.at(C, (r[m], t[m]), 1)
    m = (s >= lo) & (s < hi); np.add.at(U, (r[m], t[m]), 1)
    return C, U

def decide(C, U, P):
    """C,U,P: (행수,13). 일치 / 사람확인 / 불일치.
    불일치 = 어떤 종류든 계획이 [확실, 확실+애매] 범위 밖 (애매한 물체를 어떻게 세도 못 맞춤)
    일치   = 모든 종류에서 확실한 개수 == 계획, 그리고 애매한 물체 0개
    그 밖  = 사람 확인"""
    out_range = ((P < C) | (P > C + U)).any(1)
    exact = (C == P).all(1) & (U.sum(1) == 0)
    return np.where(out_range, 'mismatch', np.where(exact, 'match', 'review'))

def score_rows(dec, is_mis):
    is_mis = np.asarray(is_mis, bool)
    n_mis = is_mis.sum(); n_ok = (~is_mis).sum()
    miss = ((dec == 'match') & is_mis).sum()
    fa = ((dec == 'mismatch') & ~is_mis).sum()
    return dict(n=len(dec), n_mismatch=int(n_mis), n_match=int(n_ok),
                miss=int(miss), miss_rate=miss / n_mis if n_mis else np.nan,
                false_alarm=int(fa), false_alarm_rate=fa / n_ok if n_ok else np.nan,
                review=int((dec == 'review').sum()), review_rate=(dec == 'review').mean(),
                auto_pass=int((dec == 'match').sum()))
