import common, pandas as pd
common.det = pd.concat([common.det, pd.read_csv(common.V2 / 'results' / 'frcnn_test' / 'frcnn_detections_test.csv', encoding='utf-8-sig')], ignore_index=True)
import render
render.ALLOW_TEST = True
C = [
 ('screws_280',[1,3],'test · 라벨 의심 (미리 정함)','screws_176.png','screws_132.png',0.64,'의심 물체: 왼쪽 세로 나사. 라벨 t03, 모델 t01(0.998), 길이 710 (t01 약 711 / t03 약 592)'),
 ('screws_281',[5,6],'test · 라벨 의심 (미리 정함)','screws_176.png','screws_176.png',0.64,'의심 물체: 위쪽 은색 나사. 라벨 t06(검정), 모델 t05(0.997), 길이 293 (t05 약 292 / t06 약 303)'),
 ('screws_282',[5,6],'test · 라벨 의심 (미리 정함)','screws_176.png','screws_176.png',0.64,'의심 물체: 아래 가운데 은색 나사. 라벨 t06(검정), 모델 t05(0.998), 길이 295'),
 ('screws_200',[6,8],'test · 모델 오판 (1개 덜 셈)','screws_002.png','screws_176.png',0.5,'놓친 물체: 긴 나사(t02) 밑에 가려진 검정 t06. 모델은 t08로 0.59 → 버려짐 · 이 쪽만 모델 상자를 0.5 이상으로 표시 (버려진 0.59 상자를 보이려고)'),
 ('screws_208',[5],'test · 모델 오판 (1개 덜 셈)','screws_002.png','screws_176.png',0.64,'놓친 물체: 위쪽에 나란히 겹친 은색 t05 2개를 상자 1개(0.999)로만 찾음'),
 ('screws_252',[4],'test · 모델 오판 (1개 더 셈)','screws_176.png','screws_002.png',0.64,'더 센 물체: 오른쪽 나무판의 검은 인쇄 글자를 t04로 찾음 (0.891, s_high 0.89 바로 위)'),
]
for c,f,k,r,r2,th,note in C:
    render.render(c,f,k,r,extra_ref=r2,out=common.HERE / 'out' / f'fail_{c}.png',mthr=th,note=note); print('ok',c)
