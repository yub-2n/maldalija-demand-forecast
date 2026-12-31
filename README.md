# 말달리자: 식품 제조사 수요예측과 비전 AI 검사

식품 제조사의 생산 데이터로 주간 생산량을 예측하고, 공개 이미지 데이터로 외관 불량 검사와 수량 검사를 시험한 프로젝트입니다. 예측 결과는 생산 관리자용 웹 앱 PlanCast에서 볼 수 있습니다.

## 폴더 안내

| 폴더 | 내용 | 주요 기술 |
| --- | --- | --- |
| [`전처리/`](전처리) | 생산계획과 생산실적을 합쳐 주 단위 학습 표 만들기 | pandas |
| [`외부데이터/`](외부데이터) | 검색량, 달력 등 외부 데이터 합치기 | pandas |
| [`모델링/`](모델링) | 1~4주 앞 생산량 예측, 평가, 예측 근거 | LightGBM, SARIMAX, Optuna, SHAP |
| [`비전/`](비전) | 비전 AI 1: 외관 불량 검사 (합격, 재검, 불합격) | PatchCore (anomalib) |
| [`비전2/`](비전2) | 비전 AI 2: 종류별 수량 검사 (일치, 사람 확인, 불일치) | Faster R-CNN (torchvision) |
| [`결과물/plancast/`](결과물/plancast) | 생산 예측과 계획 점검 웹 앱, 챗봇 | FastAPI, JavaScript, SQLite |

코드가 서로의 위치를 보고 파일을 찾으므로 폴더 이름과 자리를 바꾸지 않습니다.

## 올리지 않은 것

- **회사 데이터**: 생산 데이터, 품목 정보, 학습 표, 예측 결과. 그래서 수요예측 코드와 앱은 데이터 없이 그대로 실행되지 않습니다.
- **품목 코드 규칙**: `전처리/private_rules.json`. 형식은 [`private_rules.example.json`](전처리/private_rules.example.json)에 있습니다.
- **로그인 계정**: `결과물/plancast/config.yaml`
- **비전 사진과 모델 파일**: 아래 공개 데이터에서 직접 받습니다.

## 실행 순서

파이썬 3.9 이상에서 실행합니다.

```
python -m pip install -r requirements.txt
```

### 1. 수요예측

`제공데이터셋/`에 생산 데이터(`MES_2026-06_10.xlsx`), 품목 정보, 포장재 대응표가 있어야 합니다. `전처리/group_map.csv`(품목 분류표)도 필요합니다.

| 순서 | 폴더 | 명령 | 하는 일 |
| --- | --- | --- | --- |
| 1 | `외부데이터/정리본` | `python to_long.py`, `python merge_ext.py` | 검색량과 달력을 주 단위로 합치기 |
| 2 | `전처리` | `python join_plan_result.py` | 계획과 실적 합치기 |
| 3 | `전처리` | `python make_workorder_table.py` | 작업지시 기준 표 만들기 |
| 4 | `전처리` | `python make_features.py` | 학습 표 만들기 |
| 5 | `모델링` | `python run_baselines.py` | 비교 기준 점수 |
| 6 | `모델링` | `python lgbm_base.py`, `python sarimax_croston.py`, `python lgbm_base_ach.py` | 모델별 예측 |
| 7 | `모델링` | `python tune_optuna.py`, `python ensemble.py`, `python pi_rolling.py` | 설정 조정, 두 모델 평균, 예측 범위 |
| 8 | `모델링` | `python shap_explain.py`, `python shap_next_week.py` | 예측 근거 |
| 9 | `모델링` | `python predict.py --check` | 앱에 연결하는 예측이 평가 결과와 같은지 확인 |

`error_analysis.py`는 오차 분석, `lgbm_improve.py`와 `improve_noodle.py`는 추가 실험, `점검_1211/`은 공장 휴무 정보가 점수에 준 영향을 확인한 코드입니다.

### 2. 비전 AI 1: 외관 불량 검사

구글 코랩에서 실행합니다. 노트북 안의 드라이브 경로는 본인 폴더로 바꿉니다.

| 순서 | 파일 | 하는 일 |
| --- | --- | --- |
| 0 (선택) | `p1_visa_cashew_patchcore.ipynb` | 첫 시험 모델 |
| 1 | `vision_split_train_validate.ipynb` | 데이터 나누기, 첫 기준선 |
| 2 | `vision_model_patchcore.ipynb`, `patchcore_visa.py` | 모델 학습과 이상 점수 계산 (GPU) |
| 3 | `vision_03_thresholds_v2_3items.ipynb` | 3개 품목 기준선 비교 |
| 4 | `vision_03b_thresholds_v3_raw.ipynb` | 최종 기준선 정하기 |
| 5 | `vision_04_final_test.ipynb` | 최종 테스트 (한 번만 실행하도록 잠금) |
| 6 | `make_lots.py`, `cost_scenario.py` | 가상 로트 불량률, 비용 계산 |

`vision_pipeline.py`는 여러 노트북이 같이 쓰는 함수 모음입니다.

### 3. 비전 AI 2: 종류별 수량 검사

| 순서 | 파일 | 하는 일 |
| --- | --- | --- |
| 1 | `make_kit_table.py`, `make_plans.py` | 구성표와 시험용 계획 만들기 |
| 2 | `opencv_baseline.py` | 단순히 세는 방법 (비교용) |
| 3 | `frcnn_colab_v2.ipynb` | 물체 찾기 모델 학습 (코랩, GPU) |
| 4 | `vision2_tri_threshold_val.ipynb` | 검증 사진으로 판정 기준 정하기 |
| 5 | `vision2_tri_threshold_test.ipynb` | 최종 테스트 (한 번만 실행하도록 잠금) |
| 6 | `scripts/make_count.py`, `make_count_lots.py` | 판정 결과와 로트별 집계 |
| 7 | `scripts/run_fail.py` | 틀린 사진 비교 그림 |
| 8 | `make_adoption_table.py` | 도입 판단 기준 표 |

`scripts/` 코드에는 `opencv-python`과 `Pillow`가 더 필요합니다.

### 4. PlanCast 앱

[`결과물/plancast/README.md`](결과물/plancast/README.md)에 화면과 실행 방법이 있습니다.

## 공개 데이터 출처

| 데이터 | 쓴 곳 | 라이선스 |
| --- | --- | --- |
| [VisA](https://github.com/amazon-science/spot-diff) | 비전 AI 1 | CC BY 4.0 |
| [MVTec Screws v1.1](https://www.mvtec.com/company/research/datasets/mvtec-screws) | 비전 AI 2 | CC BY-NC-SA 4.0 (비상업) |

비전 AI 결과는 공개 데이터와 가상 계획으로 시험한 것이며, 실제 공장의 불량률이나 오류율이 아닙니다.
