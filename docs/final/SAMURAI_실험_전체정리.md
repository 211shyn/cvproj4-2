# SAMURAI 메모리·마스크 선택 개선 연구: 방법론, 구현, 결과, 한계

작성: 2026-12-18 · 코드 위치: `cvproj4-2-oracle/experiments/memory_bank_analysis/` (git worktree)

## 핵심 결론

- **메모리 선택**: GT로 완벽히 골라도 개선 폭은 +1.4~2.4 J&F(MOSE)에 그쳤습니다. GT 없이 모델 출력만으로 거르는 방식은 그 이득을 실현하지 못했습니다.
- **마스크 후보 선택**: GT 기준 개선 폭은 +4.6~5.5 J&F(MOSE)로 3~4배 큽니다. 다만 SAMURAI의 가중치 α를 조정하는 방식으로는 그중 일부(약 29%)만 얻을 수 있습니다.
- **학습 기반 후보 랭커**: GT 없는 특징 31개로 랭커를 학습했지만, 검증 비디오에서 상한 격차의 약 3%만 회복했습니다. 실제 J&F도 기준선과 차이가 없었습니다(MOSE +0.39, p=0.29). 문제는 학습 방법이 아니라 **신호 부족**입니다.

---

## 0. 공통 실험 기반

### 설정

- **모델**: SAM 2.1 Hiera-B+ 체크포인트, bf16 autocast(`vos_inference.py`와 동일).
- **데이터**
  - DAVIS 2017 val: 30개 비디오, 61개 객체
  - MOSE train: seed로 고정한 150개 비디오, 368개 객체(`configs/pilot_videos_mose_full.txt`). MOSE valid는 GT가 공개되지 않아 train에서 뽑았습니다.
- **GPU**: 3번만 사용(`CUDA_VISIBLE_DEVICES=3`). 모든 full run은 tmux 세션에서 돌렸고 로그는 파일로 남겼습니다.

### 구현 원칙

- `sam2/` 코드는 **한 줄도 수정하지 않았습니다.** 모든 변경은 predictor **인스턴스**의 메서드를 바꿔 끼우는 방식(monkeypatch)입니다. 같은 프로세스 안의 다른 predictor에는 영향이 없습니다.
- 수정 경로를 켜되 실제로 아무것도 바꾸지 않는 설정(inert 설정)은 원본과 **logit 단위 비트 동일**함을 GPU에서 매번 검증했습니다(`scripts/verify_*.py`). 선택 규칙은 stub 모델로 CPU 단위 테스트를 했습니다(`tests/test_oracle_selection.py`, 현재 17개 통과).

### 추론 파이프라인: `scripts/run_inference.py`

- **변형 생성**: config의 `variants`마다 `build_sam2_video_predictor(cfg, ckpt, hydra_overrides_extra=...)`로 predictor를 만듭니다. 임계값 실험은 `++model.<파라미터>=값` override만으로 처리합니다.
- **선택기 설치**: `oracle:`, `gate:`, `mask_choice:` 키가 있으면 해당 선택기를 설치합니다. 그다음 `MemoryBankLogger`를 설치해 선택기 바깥을 감쌉니다.
- **객체별 실행**: 객체마다 따로 추적합니다(`run_object`). SAMURAI의 Kalman filter 상태가 모델 객체에 붙어 있으므로, 객체마다 `reset_state`와 `reset_motion_state`로 초기화합니다.
- **BackboneCache**: 같은 비디오에서 이미지 인코더 출력을 모든 변형이 공유해 시간을 아낍니다. 비트 동일 여부를 검증했습니다.
- **병합과 평가**: 객체 마스크는 `vos_inference`와 같은 방식(logit argmax)으로 합칩니다. 그다음 DAVIS 방식 J&F를 계산합니다.
- **저장 파일**
  - `frames.csv.gz`: 프레임별 점수와 GT IoU
  - `selection.csv.gz`: 질의 프레임별로 실제 사용된 메모리
  - `features_raw.npz`: 메모리 GAP/MGAP, obj_ptr
  - `jf.csv`
- **재개 가능**: 비디오·변형마다 `done` 마커가 있어, 중단 후 다시 돌리면 끝난 것은 건너뜁니다.

### 메모리 사용 기록: `utils/memory_logger.py`

- `output_dict`의 프레임별 출력 dict를 `TracedDict`로 바꿉니다. `TracedDict`는 동작이 원본 dict와 같고, 키를 읽을 때만 기록합니다.
- 질의 프레임의 메모리를 준비하는 동안 어떤 프레임의 어떤 키가 읽혔는지로 실제 사용 여부를 판정합니다.
  - `maskmem_features`를 읽었으면 공간 메모리로 사용
  - `obj_ptr`를 읽었으면 object pointer로 사용
  - `best_iou_score`를 읽었으면 SAMURAI 필터가 검사한 프레임
- 모델 계산은 건드리지 않습니다.

### 집계: `scripts/oracle_summary.py`

- **J&F**: 모든 변형이 끝낸 비디오만 대상으로 객체 평균을 냅니다.
- **paired 비교**: 비디오 단위로 baseline과의 차이를 냅니다. 평균, bootstrap 95% CI, Wilcoxon p, 좋아진/나빠진/같은 비디오 수를 보고합니다.
- **오염 비율**: 사용된 non-cond 메모리 중 GT IoU가 0.1/0.3/0.5 미만인 비율입니다.
- **기타**: 메모리 나이(질의 프레임과의 거리)와 KF 안정 비율도 냅니다.
- **sanity**: Oracle 변형에서는 "나쁘다고 판정된 메모리가 사용된 횟수"를 셉니다.

### 기준선

| 모델 | DAVIS J&F | MOSE J&F |
|---|---|---|
| sam2 (SAM 2.1, `min_obj_score_logits=0`) | 89.72 | 77.85 |
| SAMURAI 원본 (`min_obj_score_logits=-1`) | — | 75.74 |
| samurai_objthr0 (SAMURAI, `min_obj_score_logits=0`) | 88.94 | 77.76 |

SAMURAI 원본은 object score 임계값이 -1이라서 물체가 없는 프레임에도 마스크를 냅니다. 이 설정 하나로 MOSE에서 약 2점을 잃습니다. 이후 SAMURAI 실험은 모두 `objthr0`을 기준으로 했습니다.

### 원래 SAMURAI 메모리 선택 규칙 (`sam2_base.py:663-687`)

1. 질의 프레임 q에서 i = q-1부터 2까지 거꾸로 훑습니다.
2. 다음 세 조건을 모두 만족하는 프레임만 남깁니다.
   - predicted IoU > 0.5
   - object score > 0
   - KF score가 없거나 0보다 큼
3. 15개가 모이면 멈춥니다.
4. q-1은 조건과 관계없이 강제로 추가합니다.
5. 마지막 6개를 조건 프레임과 함께 씁니다. 시간 위치 인코딩(t_pos)은 실제 시간 거리가 아니라 순서대로 붙입니다.

---

## 1. 메모리 선택 Oracle (GT로 거르기)

### 방법

추적 중 프레임마다 GT IoU를 재서, 기준 τ에 못 미치는 프레임은 메모리로 쓰지 않습니다. 메모리를 완벽하게 골랐을 때의 **상한**을 재는 실험입니다.

### 구현: `utils/oracle_selection.py`의 `OracleMemorySelector`

**판정**
- `_run_single_frame_inference`를 감싸서 프레임 출력 직후 `_judge`를 호출합니다.
- 저해상도 예측을 원본 해상도로 bilinear 보간한 뒤 void(255)를 제외하고 GT와 IoU를 잽니다.
- 판정 규칙
  - GT에 물체가 있으면: IoU ≥ τ일 때 good
  - GT에 물체가 없으면: 예측이 비어 있을 때 good

**선택**
- `_prepare_memory_conditioned_features`를 줄 단위로 그대로 복사한 함수로 교체했습니다. 변경한 줄에는 `# ORACLE` 표시를 달았습니다.
- SAMURAI 규칙
  - 필터 조건에 `sel.is_good(q, i)`를 추가했습니다.
  - q-1 강제 추가도 `is_good`일 때만 합니다.
- SAM 2 규칙(최근 6프레임)
  - **backfill**(기본): good인 가장 최근 6개를 순서대로 씁니다. 빠진 자리는 더 오래된 프레임으로 채워집니다.
  - **no-backfill**: 원래 창(q-6..q-1)을 그대로 두고 bad 프레임 자리만 비웁니다. 실제 시간 거리를 t_pos로 유지합니다.

**옵션**
- `obj_ptr`: bad 프레임의 object pointer도 제거합니다.
- `max_age`: 오래된 메모리를 bad로 처리합니다.
- `protect_recent`: q-1은 항상 good으로 처리합니다(6번 실험에서 추가).
- 정방향, stride 1 추적만 지원합니다(assert로 확인).

**검증**
- τ를 끄면 원본과 비트 동일합니다(`verify_oracle_equivalence.py`).
- 단위 테스트로 선택된 프레임 목록과 t_pos를 확인했습니다.

### 결과 (MOSE)

| 변형 | J&F | 비교 |
|---|---|---|
| oracle_sam2 τ=0.1 / 0.3 / 0.5 | 80.15 / 80.12 / 80.27 | sam2 대비 약 +2.4 |
| oracle_samurai_objthr0 τ=0.5 | 79.84 | objthr0 대비 +2.1 |
| oracle_samurai τ=0.5 + obj_ptr | 78.18 | — |
| oracle_sam2 τ=0.5, no-backfill | 79.57 | sam2 대비 +1.37 (p=0.001) |
| 위 + q-1 보호 | 78.50 | sam2 대비 +0.56 (p=0.009) |

- DAVIS는 88.9~90.0 범위로 거의 변화가 없습니다.
- sanity: bad 판정 메모리의 사용 횟수는 0이었습니다(q-1 보호 변형은 설계상 예외).

### 해석

- 메모리를 완벽하게 골라도 얻는 이득은 약 1.4~2.4점입니다.
- 이 가운데 약 0.8점은 **실제로 틀린 q-1을 빼는 데서** 나옵니다.

---

## 2. SAMURAI 임계값 sweep

### 방법

메모리 필터의 두 임계값을 바꿔 가며 J&F를 쟀습니다.
- `memory_bank_iou_threshold`(기본 0.5): 0, 0.3, 0.7, 0.8, 0.9, 0.95
- `stable_ious_threshold`(KF 안정 판단 기준, 기본 0.3): 0, 0.1, 0.5, 0.7, 0.8, 0.9

### 구현

- config만 바꿨습니다(`configs/threshold_sweep_full.yaml`, `++model.<파라미터>=값`). 코드 경로는 원본 그대로입니다.
- `oracle_summary.py`에 다음 기능을 추가했습니다.
  - `--baselines`, `--prefix` 옵션
  - 메모리 나이, 나이 6 초과 비율, KF 안정 비율 열

### 결과 (MOSE, 2340 run)

| 설정 | 결과 |
|---|---|
| memiou 0~0.8 | 변화 없음(유의하지 않음) |
| memiou 0.9 | −0.76 (p=0.014) |
| memiou 0.95 | −2.45 (p<0.001). 메모리 평균 나이 5.3→10.5, 치명적 오염(GT IoU<0.1) 6.4%는 그대로 |
| stable 임계값 전 범위 | J&F 변화 ±0.12 이내. KF 안정 비율은 77%→23%로 크게 변함 |

### 해석

- predicted IoU는 나쁜 메모리를 가려내는 신호로 약합니다.
- 임계값을 높이면 치명적 프레임은 그대로 통과하고, 메모리만 오래된 것으로 바뀝니다.

---

## 3. Phase 0: 오프라인 신호 분석

### 방법

새 추론 없이 기존 run의 기록만으로 분석했습니다. 질문은 "GT 없이 계산할 수 있는 신호 중 무엇이 치명적으로 틀린 메모리 프레임을 가장 잘 구별하는가"입니다.

### 구현: `scripts/feature_signal_analysis.py`

**입력**: `frames.csv.gz`(`video_name`은 문자열로 읽음)와 `features_raw.npz`(`maskmem_mgap`, `maskmem_gap`, `obj_ptr`).

**라벨**
- `cat`: GT IoU < 0.1, 또는 GT에 물체가 없는데 예측이 있음
- `bad`: GT IoU < 0.5, 또는 GT에 물체가 없는데 예측이 있음
- `catp`: GT에 물체가 있고 IoU < 0.1

**신호** (모두 인과적: 프레임 t는 t 이하 정보만 사용)
- `pred_iou`, `obj_score`, `kf_score`
- MGAP, GAP, ptr 각각에 대해
  - `anchor`: 조건 프레임과의 cosine 유사도
  - `proto`: 신뢰 프레임(predicted IoU > 0.5이고 object score > 0)의 EMA(0.2)와의 cosine
  - `prev`: 직전 프레임과의 cosine
  - `zanchor`: 그 객체의 과거 anchor 값 대비 z-score
- 로지스틱 회귀 `lr_base`, `lr_feat`: 비디오 단위 GroupKFold 교차검증

**지표**
- AUROC, AUPRC
- 좋은 프레임을 5%/10% 잘못 거부할 때 치명적 프레임을 잡는 비율(recall)
- pred_iou 대비 AUROC 차이의 비디오 bootstrap CI

**대상 집단**: 전체 프레임과, SAMURAI 필터를 통과한 프레임("pass")을 따로 봤습니다.

### 결과 (MOSE, 필터 통과 프레임, objthr0)

| 신호 | AUROC (cat) | 오탐 5%에서 잡는 비율 |
|---|---|---|
| predicted IoU | 0.59 | 12% |
| object score | 0.78 | 34% |
| anchor MGAP | 0.75 (pred IoU 대비 +0.16, CI [0.06, 0.28]) | 8% |
| proto, prev | 더 약함 | — |
| obj_ptr | ≈0.47 | — |
| lr_feat | 0.81 | 27% |

- 치명적 프레임의 39%는 "GT에 물체가 없는데 예측이 있는" 경우였습니다.

### 해석

- object score가 가장 쓸 만한 신호입니다.
- 하지만 오탐을 낮게 유지하면 잡아내는 비율이 30% 안팎으로 제한됩니다.

---

## 4. Object score 게이트 sweep

### 방법

SAMURAI 메모리 필터의 object score 문턱을 0에서 1~6으로 올렸습니다.

### 구현

- config만 바꿨습니다(`configs/objscore_sweep_full.yaml`).
- 설정: `++model.min_obj_score_logits=0.0`, `++model.memory_bank_obj_score_threshold=N`

### 결과 (MOSE, objthr0 대비, 1440 run)

| 문턱 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| ΔJ&F | +0.46 | +0.42 | +0.31 | +0.48 (78.07, p=0.60) | −0.30 (p=0.044) | −0.94 (p=0.023) |

- 문턱 4: 치명적 오염 6.6%→4.7%로 줄었지만, 메모리 나이는 5.7→7.9로 늘었습니다. sam2와는 차이가 0.00입니다.
- DAVIS: 문턱 3까지는 변화가 없고, 그 이상은 소폭 하락했습니다.

### 해석

오염을 줄인 효과와 메모리가 오래된 손해가 서로 상쇄됩니다.

---

## 5. GT 없는 gated 메모리 선택, 1차

### 방법

모델 자신의 출력만으로 프레임을 판정해 메모리에서 뺐습니다. 1번 Oracle의 실전 버전입니다.

### 구현: `utils/gated_selection.py`의 `GatedMemorySelector`

- `OracleMemorySelector`를 상속해 선택 함수 복사본, backfill, obj_ptr 옵션을 그대로 씁니다. **판정만** 다릅니다.
- `set_target`은 GT를 버립니다. 객체 id만 남겨 GT를 볼 수 없게 했습니다.
- `_run_single_frame_inference`를 원본 기준으로 다시 감싸고, 출력마다 `_judge_out`을 호출합니다.
  - **object gate**: 0 < object score < obj_thr이면 bad.
    - `keep_empty`(기본 켜짐): object score ≤ 0인 프레임, 즉 모델이 "물체 없음"으로 예측한 프레임은 유지합니다.
  - **anchor gate**: 메모리 feature의 마스크 가중 평균(MGAP, `mask_guided_average_pool`)과 조건 프레임 MGAP의 cosine이 anchor_thr 미만이면 bad.
    - 조건 프레임 MGAP는 메모리 인코딩이 끝난 `cond_frame_outputs`에서 가져옵니다.
  - `maskmem_features`가 아직 없는 프롬프트 프레임은 판정하지 않습니다.
- 문턱값은 Phase 0 결과에서 손으로 정했고, J&F로 튜닝하지 않았습니다.
  - obj 4: 좋은 프레임 약 8%를 거부하고 치명적 프레임 약 50%를 잡음
  - anchor 0.4: 각각 약 9%, 23%
- `utils/oracle_selection.py`에 `backfill=False` 경로를 추가했습니다.
  - SAMURAI 규칙: 최근 6프레임 창 밖은 훑지 않습니다.
  - SAM 2 규칙: 창을 고정하고 bad 자리를 비웁니다.

**검증** (`scripts/verify_gated_equivalence.py`)
- inert gate 3종(sam2 no-backfill, sam2 backfill, samurai backfill)이 원본과 비트 동일했습니다.
- active gate에서 bad 메모리 사용 0회, 창보다 오래된 메모리 사용 0회를 확인했습니다.

### 결과 (MOSE, sam2 대비, 2160 run)

| 변형 | ΔJ&F |
|---|---|
| obj 2 | −0.77 |
| obj 4 + backfill | −1.73 |
| obj 4 | −2.78 |
| obj 4 + ptr | −2.89 |
| SAMURAI 규칙 + obj 4 + backfill | −2.42 |
| SAMURAI 규칙 + obj 4 | −3.61 |
| anchor 0.4 | −4.98 |
| obj 4, keep_empty 끔 | −5.89 |
| obj 4 + anchor 0.4 | −6.52 |

**원인 진단** (`selection.csv.gz` 집계)
- gate가 **q-1을 질의의 약 15%에서 제거**했습니다.
- 쓸 수 있는 메모리가 0개인 질의가 3.5~9% 생겼습니다.
- anchor gate는 외형이 바뀐 정상 프레임을 대량으로 거부했습니다.
- keep_empty를 끄면 오염은 4.3%까지 줄었지만 성능은 가장 크게 떨어졌습니다.

---

## 6. GT 없는 gated 메모리 선택, 2차 (q-1 보호)

### 방법

5번과 같되, q-1은 어떤 판정을 받아도 메모리에 넣었습니다. 원본 SAMURAI의 q-1 강제 추가와 같은 처리입니다.

### 구현

- `OracleMemorySelector`와 `GatedMemorySelector`에 `protect_recent` 옵션을 추가했습니다. `is_good(q, q-1)`이 항상 True를 반환합니다.
- 단위 테스트 2개를 추가했습니다(SAM 2 no-backfill/backfill, SAMURAI 규칙).
- baseline 3종은 1차 결과를 심볼릭 링크로 재사용해 다시 돌리지 않았습니다(`done` 마커로 건너뜀).
- smoke 검증: SAMURAI 규칙 + obj 4 + backfill + q-1 보호 변형이 objgate_4와 두 비디오에서 J&F가 완전히 같았습니다.

### 결과 (MOSE, sam2 대비, 1260 run)

| 변형 | ΔJ&F | p |
|---|---|---|
| Oracle + q-1 보호 (이 정책의 상한) | +0.56 | 0.009 |
| obj 2 | +0.18 | 0.85 |
| obj 4 | +0.12 | 0.38 |
| **obj 4 + backfill** | **+0.53** | 0.53 (44 좋아짐 / 43 나빠짐) |
| anchor 0.4 | −0.44 | 0.08 |
| SAMURAI 규칙 + obj 4 | −1.25 | 0.016 |
| SAMURAI 규칙 + obj 4 + backfill | −0.06 | 0.67 (= objgate_4, 78.04) |

- DAVIS: obj 2는 −0.01, obj 4 계열은 약 −0.45입니다.

### 해석

- 1차의 손실은 q-1 제거가 원인이었습니다.
- q-1을 지키면 개선 여지 자체가 +0.56으로 작아집니다.
- 최선의 gate는 이 상한의 약 95%를 회복했지만 통계적으로 유의하지 않습니다.

---

## 7. 마스크 후보 선택 Oracle과 α sweep

### 방법

디코더가 프레임마다 내는 후보 마스크 3개 중 하나를 고르는 규칙의 상한을 쟀습니다. 원래 규칙은 다음과 같습니다.
- KF 안정 구간: argmax(α·KF IoU + (1−α)·predicted IoU), b+ 모델의 α = 0.25
- 그 외(init/warmup, SAM 2): argmax(predicted IoU)

비교한 변형은 세 종류입니다.
- GT 최선 후보를 고르는 Oracle
- 고정 α를 0, 0.1, 0.5, 0.75, 1.0으로 바꾼 sweep
- 같은 궤적에서 한 단계만 바꿔 보는 반사실 분석

### 구현: `utils/mask_choice.py`의 `MaskChoiceSelector`

**hook 삽입**
- `inspect.getsource`로 `_forward_sam_heads` 원본 소스를 가져옵니다.
- 선택 `argmax` 4줄(init, warmup, stable, sam2)만 `self._mask_choice_hook(...)` 호출로 바꿉니다. 각 줄이 정확히 한 번씩 바뀌었는지, 남은 `argmax`가 없는지 assert로 확인합니다.
- `sam2_base` 모듈의 전역 변수 환경에서 다시 컴파일해 인스턴스에 붙입니다.
- hook은 **후보 인덱스만** 반환합니다. 그래서 출력 마스크, 메모리 인코딩, obj_ptr, `best_iou_score`, KF 업데이트는 모두 원래 코드가 그 선택을 따라 처리합니다.
- `_run_single_frame_inference`를 감싸 현재 프레임 번호와 영상 해상도를 hook에 전달합니다. GT는 `run_object`가 `oracle_selector.set_target`으로 넘겨줍니다.

**후보 GT 점수**
- `low_res_multimasks`를 원본 해상도로 보간한 뒤 void를 제외하고 후보별 IoU를 잽니다.
- GT에 물체가 없으면 빈 후보는 1, 나머지는 0으로 봅니다.

**모드**
- **observe**: 원래 선택을 반환하고 기록만 합니다. 기록 항목은 후보별 predicted IoU, KF IoU, GT 점수, 단계, 원래 선택, 실제 선택입니다.
- **oracle**: GT 점수가 가장 높은 후보를 고릅니다.
  - 동점이면 원래 선택을 유지합니다.
  - 원래 선택이 동점 후보 중에 없으면, 동점 후보 중 모델 점수가 가장 높은 것을 고릅니다.
  - 주석 없는 프레임은 원래 선택을 따릅니다.

**연결과 분석**
- `run_inference.py`가 config의 `mask_choice:` 키로 선택기를 설치하고, 기록을 `mask_choice.csv.gz`로 저장합니다.
- α sweep은 `++model.kf_score_weight=값` override로 돌립니다.
- 분석 스크립트 `scripts/mask_choice_analysis.py`
  - 후보 간 GT 점수 차이, 원래 선택이 최선인 비율, regret(최선 − 선택)을 단계별로 냅니다.
  - KF 안정 프레임에서 α를 0~1(0.05 간격)로 바꿔 각 α가 고를 후보를 계산합니다.
  - "어떤 α로든 도달 가능한 최선 후보"(적응형 α 상한)와 "아무 후보나 고를 수 있는 최선"(Oracle)을 비교합니다.

**검증**
- 단위 테스트 2개(소스 치환, 선택 규칙)를 추가했습니다.
- GPU 검증(`scripts/verify_mask_choice.py`)
  - observe 모드가 원본과 비트 동일했습니다(sam2, SAMURAI).
  - oracle이 원래 선택보다 나쁜 후보를 고른 적이 0번이었습니다.

### 결과 (1620 run)

| 변형 | DAVIS | MOSE | MOSE: objthr0 대비 |
|---|---|---|---|
| sam2 | 89.72 | 77.85 | +0.47 |
| samurai_objthr0 (α=0.25) | 88.94 | 77.76 | — |
| **maskoracle_samurai** | **91.32** | **83.15** | **+4.61** (131 좋아짐 / 5 나빠짐, p<0.001) |
| **maskoracle_sam2** | 91.03 | **83.62** | **+5.46** (p<0.001) |
| α = 0 / 0.1 | 88.98 / 88.97 | 77.69 / 77.76 | −0.04 / −0.03 |
| α = 0.5 / 0.75 | 88.82 / 88.24 | 77.31 / 76.94 | −0.17 / −0.31 |
| α = 1.0 (모션만) | 85.53 | 75.85 | −1.62 |

**후보 통계 (MOSE, objthr0)**
- 후보 간 GT IoU 차이가 0.3을 넘는 프레임: 27%
- 원래 선택이 GT 최선인 비율: 65%
- 평균 regret: 0.029
- regret의 97%는 GT에 물체가 있는 프레임에서 나옵니다.
- Oracle은 물체가 있는 프레임의 37%에서 선택을 바꿨습니다.
- 단계별 프레임 비율과 regret

  | 단계 | 프레임 비율 | 평균 regret |
  |---|---|---|
  | init | 9% | 0.017 |
  | warmup | 34% | 0.034 |
  | stable | 57% | 0.028 |

**반사실 분석 (MOSE, KF 안정 프레임의 평균 GT IoU)**

| 선택 방식 | 평균 GT IoU |
|---|---|
| 기본 (α=0.25) | 0.7581 |
| 프레임마다 최적 α | 0.7662 (Oracle 이득의 약 29%) |
| Oracle (아무 후보나) | 0.7858 |

- GT 최선 후보가 어떤 α로든 도달 가능한 프레임: 74%
- DAVIS에서 적응형 α는 Oracle 이득의 약 45%를 얻습니다.

### 해석

- 마스크 선택은 메모리 선택보다 3~4배 큰 병목입니다. 프레임 하나의 손해는 작지만, 고른 마스크가 메모리로 들어가 이후 프레임에 누적됩니다.
- 고정 α는 0~0.25 사이에서 결과가 같고, 그보다 크면 단조롭게 나빠집니다. 평균적으로 KF 모션 점수는 후보 선택에 도움이 되지 않습니다.
- 적응형 α가 얻을 수 있는 몫도 작습니다. 이유는 세 가지입니다.
  - 두 점수의 선형 결합으로는 닿지 않는 후보가 있습니다.
  - α가 쓰이는 구간이 KF 안정 프레임뿐입니다.
  - α가 적용되지 않는 warmup 구간의 regret이 오히려 더 큽니다.
- 선택이 정확해지면 KF와 SAMURAI의 메모리 규칙은 이점이 없습니다. MOSE에서 sam2 기반 Oracle(83.62)이 SAMURAI 기반 Oracle(83.15)보다 높습니다.

---

## 8. 학습 기반 마스크 후보 랭커

### 방법

- 7장의 Oracle이 보여 준 마스크 선택 상한(+4.6~5.5 J&F)을 GT 없이 얻을 수 있는지 시험했습니다.
- 프레임마다 후보 3개 각각에 대해 GT 없이 계산되는 특징을 만들고, 각 후보의 GT IoU를 맞히도록 모델을 학습했습니다. 추론 때는 점수가 가장 높은 후보를 고릅니다.
- 학습 데이터는 평가셋과 겹치지 않는 비디오로 만들었습니다.
  - MOSE train 300개: 평가용 150개를 뺀 1357개 중에서 seed를 고정해 뽑았습니다.
  - DAVIS-2017 train 60개.
- 모델 선택은 학습 비디오의 20%를 비디오 단위로 떼어 낸 검증셋에서 했습니다. 지표는 "고른 후보의 평균 GT IoU"이고, 모델 자신의 정책으로 기록된 프레임만 씁니다.

### 구현

- **특징 기록**: `utils/mask_choice.py`
  - 훅 인자에 `object_score_logits`, `backbone_features`, `sam_output_tokens`를 추가했습니다.
  - `_run_single_frame_inference` 래퍼가 직전 프레임의 출력 마스크(조건 프레임 포함)를 저장합니다.
  - `candidate_features`는 후보별 25개 특징을 계산합니다.
    - 점수: predicted IoU(값, 최댓값과의 차이, 순위), KF IoU
    - 모양: 면적, 비어 있음 여부, stability(logit>1 대 >-1의 비율), 평균 confidence, 경계 비율
    - 직전 마스크와의 관계: mask IoU, 직전 마스크를 덮는 비율, box IoU, 중심 이동, 면적 비율
    - 후보끼리의 관계: 다른 후보와의 최대/최소 IoU
    - 프레임 정보: object score, 단계, 시점
  - `appearance_features`는 외형 특징 6개를 계산합니다.
    - 메모리가 반영된 이미지 feature를 후보 마스크 안에서 평균 내고, 직전에 고른 객체 및 그 EMA와 cosine을 잽니다.
    - 후보의 output token을 `obj_ptr_proj`로 투영한 값과 직전 object pointer 및 그 EMA의 cosine을 잽니다.
    - 마스크 안팎 feature의 cosine과 feature norm 비율도 넣었습니다.
  - observe 모드는 특징을 추가한 뒤에도 원본과 bit 단위로 같음을 GPU에서 다시 확인했습니다(`results/mask_ranker_smoke/equivalence_appearance.json`).
  - `mode="ranker"`는 학습한 모델의 argmax를 고릅니다. 예측 이득이 `margin`보다 클 때만 원래 선택을 바꿉니다.
- **랭커 모델**: `utils/mask_ranker.py`
  - `expand`는 프레임 안에서 후보끼리 비교하는 상대 특징(최댓값과의 차이, 최솟값과의 차이, 순위)을 더합니다.
  - `PointwiseRanker`: GT IoU 회귀(절대값 또는 프레임 평균 대비), 또는 "최고 후보인가" 분류.
  - `PairwiseRanker`: 후보 쌍 (i, j)에 대해 P(i가 더 좋음)을 학습합니다. 쌍마다 GT IoU 차이를 가중치로 줘서 큰 차이를 틀릴수록 손해가 크게 했습니다.
  - 모두 sklearn `HistGradientBoosting`을 씁니다.
- **학습**: `scripts/train_mask_ranker.py`. 후보 모델과 margin(0~0.2)을 검증셋에서 고르고, 전체 학습 비디오로 다시 학습합니다.
- **설정**
  - `configs/mask_ranker_train.yaml`: 학습 데이터 수집. sam2·SAMURAI 각각 자기 선택과 Oracle 선택, 360개 비디오 × 4 = 1440 run.
  - 외형 특징을 넣은 재수집은 자기 선택만 했습니다(720 run).
  - `configs/mask_ranker_eval.yaml`: 평가. 기준선은 `mask_oracle_full`에서 심볼릭 링크로 가져옵니다.

### 결과

검증 비디오, 모델 자신의 정책으로 기록된 프레임, 고른 후보의 평균 GT IoU:

| 특징 | 모델 | 기본 규칙 | 랭커 | Oracle | 회복 비율 |
|---|---|---|---|---|---|
| 기본 25개 | pairwise, margin 0.1 | 0.7712 | 0.7719 | 0.7937 | 3.1% |
| 기본 + 외형 31개 | pairwise, margin 0.1 | 0.7712 | 0.7718 | 0.7937 | 2.6% |
| 기본 25개 (학습 데이터 안에서) | pairwise | 0.7694 | 0.7818 | 0.7963 | 약 46% |

- 같은 데이터 안에서는 격차의 약 46~55%를 맞히지만, 새 비디오에서는 3% 정도만 남습니다. 비디오별 특성을 외운 것입니다.
- 가장 중요한 특징은 predicted IoU였습니다. 나머지 특징의 기여는 모두 0.001 이하였습니다.

실제 J&F (r0 랭커 = 기본 특징, pairwise, margin 0.1, 360 run):

| 변형 | 기준선 | DAVIS | MOSE | MOSE 비디오 단위 차이 |
|---|---|---|---|---|
| ranker_sam2_r0 | sam2 | 89.72 → 88.62 | 77.85 → 78.11 | +0.39 (p=0.29) |
| ranker_samurai_r0 | samurai_objthr0 | 88.94 → 88.91 | 77.76 → 77.47 | −0.07 (p=0.25) |

상한 격차가 어디에 있는지도 쟀습니다. 모델 자신의 정책, 학습 비디오 기준입니다.

- 기본 선택이 최고 후보보다 0.2 IoU 이상 나쁜 프레임은 전체의 약 4%입니다. 이 프레임들이 이득의 66%를 차지합니다.
- 이득의 98%는 객체가 실제로 있는 프레임에서 나옵니다.
- "기본 선택이 크게 틀린 프레임"을 맞히는 탐지기(`results/mask_ranker_train_app/failure_detection.json`):
  - 이득 > 0.2 기준 AUROC 0.91, 이득 > 0.5 기준 0.95입니다.
  - 하지만 그런 프레임이 3%로 드물어서 AP는 약 0.2에 그칩니다. 상위 5%를 잡으면 precision이 약 20%입니다.
  - 즉 "틀렸다"고 판단한 프레임의 약 80%는 사실 기본 선택이 맞습니다.

### 해석

- 마스크 선택의 상한은 크지만, 그 이득은 드물고 예측하기 어려운 프레임에 몰려 있습니다.
- 디코더가 이미 내놓는 점수와 마스크 모양, 그리고 이미지 feature를 마스크 안에서 평균 낸 외형 신호로는 그 프레임을 충분히 정확하게 집어낼 수 없습니다.
- 학습 방법(회귀, 분류, pairwise, margin)을 바꿔도 결과가 같았습니다. 문제는 학습 방식이 아니라 **입력 신호**입니다.
- 분포 이동을 보정하는 DAgger는 검증 성능 자체가 거의 0이라 진행하지 않았습니다. 학습 데이터에 Oracle 궤적을 섞어도(1차 수집) 달라지지 않았습니다.

---

## 전체 한계

1. **평가셋**
   - MOSE는 train 일부(150개 비디오)입니다.
   - gate 문턱을 Phase 0 분석으로 정했고, 같은 비디오로 평가했습니다. J&F로 튜닝하지는 않았지만 약한 누수가 있습니다.
   - DAVIS는 30개 비디오이고 성능이 포화 상태라 차이를 구별하는 힘이 작습니다.
2. **모델과 도메인**
   - B+ 크기 하나, bf16으로만 실험했습니다.
   - SAMURAI의 본래 도메인인 SOT 벤치마크(LaSOT 등)는 평가하지 않았습니다.
   - 다중 객체 비디오도 객체마다 따로 추적한 뒤 합치는 방식입니다.
3. **Oracle의 성격**
   - GT를 쓰는 상한이라 실제로 얻을 수 있는 성능이 아닙니다.
   - 반사실 분석은 한 단계만 바꿔 본 것이라, 선택이 이후 프레임에 퍼지는 효과는 빠져 있습니다.
4. **진단 지표**: 오염 비율은 J&F를 잘 설명하지 못했습니다. 오염이 줄어도 성능이 오르지 않는 경우가 반복됐습니다.
5. **방법론**
   - 메모리 쪽은 모두 손으로 정한 규칙과 임계값이었습니다.
   - 마스크 쪽 학습 랭커는 gradient boosting과 손으로 만든 특징만 썼습니다. 디코더나 이미지 feature 자체를 학습하는 end-to-end 방식은 시도하지 않았습니다.
6. **통계**: 대부분의 개선이 +0.5점 이하라서 150개 비디오로는 유의성을 확보하기 어렵습니다.

## 다음 방향

1. **디코더 쪽 학습 (end-to-end)**
   - 손으로 만든 특징으로는 신호가 부족했습니다. 후보 선택을 바꾸려면 디코더의 IoU head를 비디오 맥락(메모리, 직전 마스크)까지 보도록 재학습하거나 fine-tuning해야 할 가능성이 큽니다.
   - 예: IoU head를 MOSE/DAVIS train에서 "추적 상황의 GT IoU"로 다시 학습합니다. 지금 head는 단일 이미지 기준으로 학습돼 있습니다.
2. **후보를 고르는 대신 합치기**: 후보 3개를 고르지 않고 가중 평균하거나, 직전 마스크와 가까운 부분만 합칩니다. 잘못 고를 때의 손실을 줄이는 방향입니다.
3. **q-1 실패 탐지**: 메모리 쪽에 남은 약 0.8점은 틀린 직전 프레임을 정밀하게 잡아내야 얻을 수 있습니다. 다만 8장의 탐지 결과(precision 약 20%)를 보면 같은 어려움이 있을 가능성이 큽니다.

## 브랜치와 결과 위치

| 브랜치 | 커밋 | 내용 | 결과 폴더 |
|---|---|---|---|
| `research/oracle-memsel` | f11e243 | 메모리 Oracle | `results/oracle_full` |
| `research/samurai-threshold-sweep` | e50831a | 임계값 sweep | `results/threshold_sweep_full` |
| `research/objectscoresweep` | d429eb9 | Phase 0 신호 분석, object score sweep | `results/feature_signal`, `results/objscore_sweep_full` |
| `research/gated-memsel` | c6113c8 | gated 메모리 선택 1·2차 | `results/gated_memsel_full`, `results/gated_memsel_pr_full` |
| `research/mask-oracle` | e2da5ff | 마스크 Oracle, α sweep, 학습 랭커 | `results/mask_oracle_full`, `results/mask_ranker_train`, `results/mask_ranker_train_app`, `results/mask_ranker_eval` |
