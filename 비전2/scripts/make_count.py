import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
V2 = HERE.parent   # 비전2 폴더
from tri_core import *
OUT = HERE / 'count_out'; OUT.mkdir(exist_ok=True)   # 결과 원본(results/)은 덮어쓰지 않음
IOU, LO, HI, THR = 0.8, 0.64, 0.89, 0.85
MV = 'frcnn_r50fpnv2_67a393599e93'
SUSPECT = {'screws_130.png', 'screws_280.png', 'screws_281.png', 'screws_282.png'}

pe = pd.read_csv(V2 / 'plans' / 'plans_eval.csv', encoding='utf-8-sig')
lots = pd.read_csv(V2 / 'plans' / 'plans_lots.csv', encoding='utf-8-sig')
truth = pd.read_csv(V2 / 'plans' / 'lots_truth.csv', encoding='utf-8-sig')
det_all = pd.concat([pd.read_csv(V2 / 'results' / 'frcnn' / 'frcnn_detections.csv', encoding='utf-8-sig'),
                     pd.read_csv(V2 / 'results' / 'frcnn_test' / 'frcnn_detections_test.csv', encoding='utf-8-sig')], ignore_index=True)
dec_drive = {
    'val': pd.read_csv(V2 / 'eval' / 'tri_val_261218_0208' / 'tri_decisions_val.csv', encoding='utf-8-sig').query("iou == 0.8 and subset == '전체'"),
    'test': pd.read_csv(V2 / 'eval' / 'tri_test_261218_0326' / 'tri_test_decisions.csv', encoding='utf-8-sig')}

img_rows, type_rows = [], []
for split in ['test', 'val']:
    p = pe[pe.split == split].reset_index(drop=True)
    files = sorted(p.file_name.unique())
    det = det_all[det_all.split == split]
    assert sorted(det.file_name.unique()) == files
    C, U = count_matrix(after_nms(det, IOU), files, LO, HI)
    R = p.file_name.map({f: i for i, f in enumerate(files)}).to_numpy()
    P = p[[f'plan_t{t:02d}' for t in TYPES]].to_numpy()
    T = p[[f'true_t{t:02d}' for t in TYPES]].to_numpy()
    dec = decide(C[R], U[R], P)
    # 드라이브 판정과 줄마다 같은지
    chk = p[['file_name', 'variant']].assign(dec=dec).merge(dec_drive[split][['file_name', 'variant', 'decision']], on=['file_name', 'variant'])
    assert len(chk) == len(p) and (chk.dec == chk.decision).all(), f'{split} 판정 불일치'
    lj = p[['file_name', 'variant']].merge(lots[lots.split == split][['file_name', 'variant', 'lot', 'timestamp']], on=['file_name', 'variant'], how='left')
    assert len(lj) == len(p)
    for i, r in p.iterrows():
        iid = int(r.file_name[7:10])
        img_rows.append(dict(image_id=iid, variant=r.variant, kit=r.kit, lot=lj.lot[i], timestamp=lj.timestamp[i],
                             n_planned=int(P[i].sum()), n_true=int(T[i].sum()),
                             n_certain=int(C[R[i]].sum()), n_uncertain=int(U[R[i]].sum()),
                             decision=dec[i], is_mismatch=int(r.is_mismatch), mismatch_kind=r.mismatch_kind,
                             suspect=int(r.file_name in SUSPECT), split=split, model_version=MV, is_sample=0))
        for k, t in enumerate(TYPES):
            pl, ce, un = int(P[i, k]), int(C[R[i], k]), int(U[R[i], k])
            if pl == 0 and ce == 0 and un == 0 and int(T[i, k]) == 0:
                continue
            type_rows.append(dict(image_id=iid, variant=r.variant, type=f't{t:02d}', planned=pl, certain=ce, uncertain=un, true=int(T[i, k])))

ci = pd.DataFrame(img_rows)
ct = pd.DataFrame(type_rows)
# 로트 집계
L = ci[ci.lot.notna()]
g = L.groupby('lot').agg(split=('split', 'first'), n_total=('decision', 'size'),
                          n_match=('decision', lambda s: (s == 'match').sum()),
                          n_review=('decision', lambda s: (s == 'review').sum()),
                          n_mismatch=('decision', lambda s: (s == 'mismatch').sum()),
                          n_mismatch_true_chk=('is_mismatch', 'sum')).reset_index()
cl = g.merge(truth[['lot', 'lot_start', 'is_problem_lot', 'n_mismatch_true']], on='lot')
assert (cl.n_mismatch_true == cl.n_mismatch_true_chk).all() and (cl.n_total == 13).all()
cl = cl.assign(model_version=MV, is_sample=0)[['lot', 'split', 'lot_start', 'is_problem_lot', 'n_total', 'n_match', 'n_review', 'n_mismatch', 'n_mismatch_true', 'model_version', 'is_sample']]
order = {'test': 0, 'val': 1}
cl = cl.sort_values(['split', 'lot'], key=lambda s: s.map(order) if s.name == 'split' else s).reset_index(drop=True)
ci = ci.sort_values(['split', 'image_id', 'variant'], key=lambda s: s.map(order) if s.name == 'split' else s).reset_index(drop=True)
ct = ct.sort_values(['image_id', 'variant', 'type']).reset_index(drop=True)
ci.to_csv(OUT / 'count_images.csv', index=False, encoding='utf-8-sig')
ct.to_csv(OUT / 'count_types.csv', index=False, encoding='utf-8-sig')
cl.to_csv(OUT / 'count_lots.csv', index=False, encoding='utf-8-sig')
meta = dict(
    model_version=MV, model_sha256='67a393599e931dc23039b725d61b909705f65688973b9e180d553733bebab0ef',
    dataset='MVTec Screws v1.1 (공식 분할 train 269 / val 55 / test 60)',
    license='CC BY-NC-SA 4.0 (MVTec Screws, Ulrich·Follmann·Neudeck 2019, DOI 10.1515/teme-2019-0076). 계획·판정 파일도 같은 라이선스, GitHub에 올리지 않음',
    lot_size=13, plan_seed=1214, iou=IOU, thr_count=THR, s_low=LO, s_high=HI,
    decided_by='데이터·평가 담당, 모델 담당 12/18, 검증 55장 (비전2_결정_1218.md)',
    type_names={f't{t:02d}': f't{t:02d}' for t in TYPES},
    type_names_note='MVTec에 공식 이름이 없어 번호를 그대로 씀',
    decision_rule='불일치: 어떤 종류든 계획이 [확실, 확실+애매] 밖 / 일치: 모든 종류 확실=계획 & 애매 0개 / 그 밖: 사람 확인. 확실: 확신도>=0.89, 애매: 0.64~0.89 (종류 무시 겹침 0.8로 합친 뒤)',
    representative_split='test', suspect_images=sorted(SUSPECT),
    disclaimer='사진은 공개 데이터(MVTec Screws), 계획은 시뮬레이션이라 실제 공장 오류율이 아님',
    sources={'test_decisions': 'eval/tri_test_261218_0326/tri_test_decisions.csv', 'val_decisions': 'eval/tri_val_261218_0208/tri_decisions_val.csv',
             'lots': 'plans/plans_lots.csv, plans/lots_truth.csv'},
    created='2026-12-21, 데이터·평가 담당')
json.dump(meta, open(OUT / 'count_meta.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(ci), len(ct), len(cl))
print(ci.groupby(['split', 'variant', 'decision']).size())
print(cl.to_string())
