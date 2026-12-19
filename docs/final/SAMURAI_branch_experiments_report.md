# SAMURAI 개선 시도 전체 분석: 브랜치별 수정 내용과 실패 원인

> 대상 레포: `github.com/211shyn/cvproj4-2` (SAMURAI fork)
> 작성일: 2026-12-20
> 용도: 이 문서를 바탕으로 최종 보고서와 발표 자료를 만들기 위한 원자료. 모든 수치는 각 브랜치에 커밋된 결과 파일(`report.md`, `*_summary.md`, `comparison.csv` 등)에서 옮겼습니다. 마지막 실험 갈래인 `research/mask-oracle`도 커밋·push되어 있습니다. 이 보고서와 최종 보고서, 그림, 발표 자료는 같은 브랜치의 `docs/final/`에 있습니다.

---

## 0. 한눈에 보기

### 0.1 연구 질문

SAMURAI(Yang et al., 2024, arXiv:2411.11922)는 SAM 2에 학습 없이 세 가지 장치를 덧붙인 추적기입니다.

1. **칼만 필터(KF) 모션 모델**: 다음 프레임의 박스를 예측합니다.
2. **모션 인식 마스크 선택**: 디코더가 내는 후보 마스크 3개 중 하나를 `0.25 × KF-IoU + 0.75 × predicted IoU`로 고릅니다.
3. **모션 인식 메모리 선택**: predicted IoU > 0.5, object score > 0, KF score > 0인 과거 프레임만 메모리로 씁니다.

이 프로젝트는 **이 세 장치 중 어느 것을 바꾸면 성능이 오르는가**를 브랜치 단위로 시도했습니다. 결론은 다음과 같습니다.

- 어느 브랜치도 원본 SAMURAI / SAM 2.1보다 **통계적으로 유의하게 나은 GT-free 방법을 만들지 못했습니다.**
- 대신 각 실패가 **왜** 일어났는지 정량적으로 밝혔습니다. 가장 중요한 원인은 "모델이 스스로 내는 점수(predicted IoU, object score, KF score)가 실패하는 바로 그 순간에 틀린다"는 것입니다.

### 0.2 브랜치 지도

| # | 브랜치 | 갈래 | 무엇을 바꿨나 | 데이터 / 지표 | 핵심 결과 | 판정 |
|---|---|---|---|---|---|---|
| 0 | `master`, `research/baseline-samurai`, `CA-Samurai` | 원본 | 없음 (세 브랜치 모두 원본 커밋 `76ba195`) | – | – | 기준 |
| 1 | `SAMURAI_BM` | 인프라 | 평가 프레임워크(sambench) 추가, 모델 코드 무수정 | LaSOT / AUC | 원본 재현 검증, 숨은 차이 2개 발견 | 기반 작업 |
| 2 | `research/adaptive-motion-samurai` | 모션 모델 | KF를 CA, 적응형 노이즈, 둘의 결합으로 교체 | LaSOT 280 / AUC | −0.22 ~ −0.66, 모두 유의하지 않음 | **실패** |
| 3 | `research/memory-bank-analysis` | 메모리 분석 | 로깅만 (메모리 feature, 선택 기록) | DAVIS 30 + MOSE 150 / J&F | 메모리 선택은 오염을 줄이지만 J&F는 그대로. MOSE −3.4의 원인은 object threshold | 진단 |
| 4 | `research/oracle-memsel` | 메모리 상한 | GT로 메모리 고르기 (Oracle) | 같음 | 상한 +2.2 (p<0.001) | 상한 측정 |
| 5 | `research/samurai-threshold-sweep` | 메모리 규칙 | 메모리 IoU 임계값, KF 안정 임계값 sweep | 같음 | 기본값보다 나은 설정 없음 | **실패** |
| 6 | `research/objectscoresweep` | 메모리 신호·규칙 | GT-free 신호 분석, object score 게이트 sweep | 같음 | 최선 +0.48 (p=0.60) | **실패** |
| 7 | `research/gated-memsel` | 메모리 규칙 | GT-free 게이트로 나쁜 메모리 제거 | 같음 | 1차 −0.8 ~ −6.5, 2차 최선 +0.53 (p=0.53) | **실패** |
| 8 | `research/mask-oracle` | 마스크 선택 | 마스크 Oracle, α sweep, 학습 랭커 | 같음 | 상한 +4.6~5.8이지만 랭커 −0.07 / +0.39 (n.s.) | **실패** + 진단 |

### 0.3 브랜치 계보

```
76ba195 (원본 SAMURAI = master = baseline-samurai = CA-Samurai)
 ├── SAMURAI_BM (906a1e9, LaSOT 평가 프레임워크)
 │    └── research/adaptive-motion-samurai (fe9ac26 모션 모델, 418243e 결과)
 └── research/memory-bank-analysis (c347432, 0588cec, e2cce96)
      └── research/oracle-memsel (f11e243)
           └── research/samurai-threshold-sweep (e50831a)
                └── research/objectscoresweep (d429eb9)
                     └── research/gated-memsel (c6113c8)
                          └── research/mask-oracle (e2da5ff 마스크 실험, 이후 docs/final 문서)
```

두 갈래가 독립적으로 진행됐습니다.

- **LaSOT 모션 갈래**: SAMURAI 논문의 원래 과제인 단일 객체 추적(박스, SOT)에서 KF 자체를 바꿨습니다.
- **DAVIS/MOSE 메모리·마스크 갈래**: 비디오 객체 분할(VOS, 마스크 프롬프트)에서 메모리 선택과 마스크 선택을 바꿨습니다. 각 브랜치가 앞 브랜치의 결과 위에 쌓였습니다.

### 0.4 핵심 수치 요약 (발표용)

| 항목 | 값 | 출처 |
|---|---|---|
| LaSOT AUC, SAM 2.1 → SAMURAI (Hiera-tiny) | 66.77 → 70.55 (+3.78) | adaptive-motion |
| LaSOT AUC, CA / 적응형 / 적응형 CA | 70.22 / 70.33 / 69.89 (모두 n.s.) | adaptive-motion |
| MOSE J&F, SAM 2.1 / SAMURAI (Base+) | 77.85 / 75.74 (−3.4, p=0.001) | memory-bank-analysis |
| 위 손실의 원인 | object threshold −1 (−3.4, p=1e-4). 메모리 선택은 −0.2 (n.s.) | memory-bank-analysis |
| 메모리 Oracle 상한 (MOSE) | sam2 기준 +2.21 (p<0.001, 68 / 24) | oracle-memsel |
| 메모리 GT-free 최선 | +0.53 (p=0.53) | gated-memsel |
| 마스크 Oracle 상한 (MOSE) | +4.61 (SAMURAI) / +4.99 (sam2), 150개 중 131개 개선 | mask-oracle |
| 마스크 학습 랭커 | 새 비디오에서 Oracle 격차의 3% 회복, J&F −0.07 / +0.39 (n.s.) | mask-oracle |

---

## 1. 배경: SAMURAI의 구조와 손댈 수 있는 지점

### 1.1 한 프레임의 처리 순서

1. 이미지 인코더(Hiera)가 프레임 feature를 만듭니다.
2. **메모리 어텐션**: 조건 프레임(첫 프레임 프롬프트), 최근 메모리 최대 6개, object pointer 최대 16개를 참조해 feature를 갱신합니다.
3. 마스크 디코더가 후보 마스크 3개, 각 후보의 predicted IoU, object score logit 1개를 냅니다.
4. **마스크 선택**: 3개 중 하나를 출력합니다.
5. 고른 마스크로 KF를 갱신하고, 메모리 인코더가 이 프레임의 메모리(`maskmem_features`)와 object pointer(`obj_ptr`)를 만들어 저장합니다.

### 1.2 SAMURAI가 SAM 2에서 바꾼 것 (코드 기준, `sam2/sam2/modeling/sam2_base.py`)

| 장치 | SAM 2 | SAMURAI |
|---|---|---|
| 모션 모델 | 없음 | 8차원 상태 `[x, y, a, h, vx, vy, va, vh]`의 등속(CV) KF. 노이즈는 높이 h에 비례(위치 1/20, 속도 1/160) |
| 마스크 선택 | argmax(predicted IoU) | 3단계. **init**: KF 초기화. **warmup**(안정 프레임 < 15): argmax(predicted IoU). **stable**: argmax(0.25 × KF-IoU + 0.75 × predicted IoU). predicted IoU < 0.3이면 KF를 리셋 |
| 메모리 선택 | 직전 6개 프레임(q-1 … q-6) | q-1부터 2까지 거꾸로 훑으며 predicted IoU > 0.5, object score > 0, KF score > 0인 프레임을 최대 15개 모은 뒤 q-1을 강제로 넣고 마지막 6개 사용. 오래된 프레임도 들어올 수 있음 |
| object pointer | 조건 프레임 + 최근 15개 | **SAM 2와 동일** (SAMURAI의 선택이 적용되지 않음) |
| 물체 존재 문턱 `min_obj_score_logits` | 0 | **−1** (논문에 없는, config로만 들어간 차이) |

### 1.3 이 프로젝트가 건드린 지점

| 지점 | 브랜치 |
|---|---|
| KF 모션 모델 자체 | adaptive-motion-samurai |
| 메모리 선택 규칙 | oracle-memsel, threshold-sweep, objectscoresweep, gated-memsel |
| 마스크 후보 선택 규칙 | mask-oracle |
| 분석 전용 (수정 없음) | SAMURAI_BM, memory-bank-analysis |

---

## 2. 공통 실험 설계

### 2.1 두 가지 평가 설정

| | LaSOT 갈래 | DAVIS/MOSE 갈래 |
|---|---|---|
| 과제 | 단일 객체 추적(SOT), 첫 프레임 GT **박스** 프롬프트 | 비디오 객체 분할(VOS), 첫 프레임 GT **마스크** 프롬프트 |
| 데이터 | LaSOT test 280개 시퀀스 | DAVIS 2017 val 30개 비디오(61개 객체), MOSE train에서 시드로 뽑은 150개 비디오(368개 객체). MOSE valid는 공개 GT가 없어 train을 사용 |
| 모델 | SAM 2.1 Hiera-**tiny** | SAM 2.1 Hiera-**Base+** |
| 지표 | Success AUC, Precision, Norm. Precision (pytracking 방식) | J&F (DAVIS 방식) |
| 통계 | 시퀀스 단위 paired bootstrap CI, Wilcoxon | 비디오 단위 paired bootstrap 95% CI, Wilcoxon signed-rank, 좋아진/나빠진 비디오 수 |

### 2.2 구현 원칙

- **원본 코드 무수정 (VOS 갈래)**: `sam2/` 아래 파일은 하나도 바꾸지 않았습니다. 바꿀 함수를 예측기 인스턴스 단위로 덮어쓰거나(monkeypatch), 소스를 복사해 몇 줄만 바꾼 뒤 다시 컴파일해 붙였습니다.
- **원본 코드 수정 (모션 갈래)**: `sam2_base.py`와 config를 직접 고쳤습니다. 단, 기본값 `motion_model: cv`일 때는 원본과 같은 코드 경로를 탑니다.
- **비트 동일 검증**: 모든 브랜치에서 "새 기능을 끈 상태(inert)"의 출력이 원본과 비트 단위로 같음을 확인한 뒤 실험했습니다. 예를 들어 모션 갈래는 LaSOT 5개 시퀀스 15,126개 프레임이 모두 동일했습니다.
- **상태 리셋**: 원본 SAMURAI는 KF 상태를 모델 속성으로 들고 있어서 `reset_state()`로 지워지지 않습니다. 모든 실험에서 객체와 비디오마다 KF를 명시적으로 리셋했습니다.
- **튜닝 금지**: 하이퍼파라미터는 평가셋에서 튜닝하지 않았습니다. 게이트 문턱은 별도 오프라인 분석(Phase 0)으로 미리 정했고, 랭커는 평가셋과 겹치지 않는 학습 비디오로 만들었습니다.

### 2.3 결과를 읽을 때 주의할 점

- **두 종류의 J&F 차이**: "객체 평균 J&F"의 차이(예: 77.76 → 83.15 = +5.39)와 "비디오 단위 paired 차이의 평균"(+4.61)은 값이 다릅니다. 통계 검정은 항상 비디오 단위입니다.
- **DAVIS는 포화돼 있습니다**: 대부분 변형이 88.5~90.0 범위이고, 30개 비디오 중 실제로 바뀌는 비디오가 몇 개뿐이라 검정력이 낮습니다.
- **MOSE는 train split입니다**: SAM 2 학습 데이터에 MOSE train이 포함됐을 수 있어 절대값은 낙관적일 수 있습니다. 모든 모델이 같은 체크포인트를 쓰므로 비교 자체는 유효합니다.

---

## 3. 브랜치 1: `SAMURAI_BM` — 평가 프레임워크와 기준선 재현

### 3.1 목적

개선을 시도하기 전에 **같은 체크포인트로 SAM 2.1과 SAMURAI를 공정하게 비교할 수 있는 도구**를 만드는 단계입니다.

### 3.2 수정 내용 (커밋 `906a1e9`, 56개 파일 +5218줄, 모델 코드 무수정)

- `experiment/src/sambench/`: LaSOT 로더, pytracking 방식 지표(AUC, P, NP), 시퀀스별 실패 격리와 재개, KF 내부 상태 디버그 로그, 리포트와 시각화, Google Drive 업로드.
- `experiment/run_baseline.py`: `--model sam2 samurai --size tiny` 형태로 두 추적기를 같은 체크포인트로 실행합니다.
- `experiment/scripts/verify_baseline_equivalence.py`: 원본 upstream SAM 2.1과 출력이 비트 동일한지 확인합니다.
- 테스트 65~73개(지표를 pytracking 함수와 수치 대조 포함).
- `experiment/docs/CODE_ANALYSIS.md`: fork와 upstream SAM 2.1의 코드 차이 분석.

### 3.3 결과와 발견

- SAM 2 기준선이 upstream SAM 2.1과 비트 동일함을 두 클립에서 확인했습니다.
- LaSOT 280개 기준선(이후 브랜치에서 측정): **SAM 2.1 AUC 66.77, SAMURAI 70.55** (Hiera-tiny). SAMURAI의 이점이 SOT에서는 재현됩니다.
- 코드 분석으로 찾은 **숨은 차이 두 가지**가 이후 실험에 큰 영향을 줬습니다.
  1. SAMURAI config의 `min_obj_score_logits`가 −1입니다(upstream 0). 그래서 SAM 2 기준선은 이 값을 0으로 되돌려 실행해야 공정합니다.
  2. KF 상태가 `reset_state()`로 지워지지 않습니다. 원본 스크립트는 비디오마다 예측기를 새로 만들어 문제가 안 되지만, 예측기를 재사용하면 상태가 새어 나갑니다.
- 기타 원본 문제: 빈 마스크(`[0,0,0,0]`)가 xyah `[0,0,0,1]`로 바뀌어 KF 관측으로 쓰입니다. 그러면 KF 상태가 이미지 원점 쪽으로 끌려갑니다.

### 3.4 의의

이 브랜치는 개선 시도가 아니라 기반 작업입니다. 다만 "숨은 config 차이(object threshold)"를 처음 짚어 냈고, 이것이 브랜치 3에서 MOSE 성능 하락의 실제 원인으로 확인됩니다.

---

## 4. 브랜치 2: `research/adaptive-motion-samurai` — 칼만 필터 개선

### 4.1 가설

원본 KF는 **등속(CV)** 모델이고 노이즈가 고정입니다. 그래서 두 가지 문제가 예상됐습니다.

- 가속이나 방향 전환 때 예측이 늦게 따라갑니다.
- 모든 마스크 관측을 똑같이 믿기 때문에, 틀린 마스크 하나가 모션 상태를 오염시킵니다.

검증할 가설은 4개였습니다.

| 가설 | 내용 |
|---|---|
| H1 | 등가속(CA) 모델이 모션 예측 오차를 줄인다 |
| H2 | 마스크 신뢰도로 관측 노이즈 R을 키우면 나쁜 마스크의 영향이 줄어든다 |
| H3 | innovation(NIS) 기반으로 프로세스 노이즈 Q를 키우면 급격한 움직임에 빨리 적응한다 |
| H4 | CA + 적응형 노이즈가 복잡한 움직임에서 추적을 개선한다 |

### 4.2 수정 내용 (커밋 `fe9ac26`, 27개 파일 +2569줄)

**새 파일 `sam2/sam2/utils/motion_models.py` (330줄)**

- `MotionKalmanFilter(order, adaptive)`로 4가지 모델을 하나의 구현으로 만들었습니다.
  - `cv`: 원본 `KalmanFilter`와 비트 동일.
  - `ca` (E2): 12차원 상태 `[x, y, a, h, v×4, acc×4]`. F = [[I, dt·I, dt²/2·I], [0, I, dt·I], [0, 0, I]]. 가속 노이즈 std = h/1280(속도 가중치의 1/8, 원본의 위치→속도 비율과 같게), 종횡비 가속 1.25e-6, 초기 가속 std는 프로세스 std의 10배.
  - `adaptive_cv` (E3): CV 상태에 적응형 노이즈를 붙였습니다.
    - 관측 노이즈: R_t = R_base × (1 + 4(1 − c_t)), 여기서 c_t = clip(predicted IoU, 0, 1) × sigmoid(object logit)는 **고른 마스크**의 신뢰도입니다.
    - 프로세스 노이즈: NIS = innovᵀ S⁻¹ innov로 계산한 q_scale(EMA β=0.8, 목표 1 + c_t × max(0, NIS/9.4877 − 1), 최대 5, c_t < 0.5이면 올리지 않음)을 다음 예측의 Q에 곱합니다.
    - 빈 마스크는 관측으로 쓰지 않습니다(`motion_skip_invalid_obs`).
  - `adaptive_ca` (E4): CA 상태 + 적응형 노이즈.

**`sam2/sam2/modeling/sam2_base.py` (+79줄)**

- 생성자에 `motion_model`과 하이퍼파라미터 11개(dt, CA 노이즈 3개, 빈 관측 건너뛰기, 적응형 노이즈 6개)를 추가하고 `build_motion_model`로 KF를 만듭니다.
- `self.kf.update(...)` 호출 두 곳을 `_kf_observe(box, mask_score, object_score_logits)`로 바꿨습니다. 적응형 모델에는 고른 마스크의 점수를 함께 넘기고, 빈 마스크는 건너뜁니다.
- KF 리셋 지점에 `self.kf.observe_missing()`을 추가했습니다.
- `reset_motion_state()`를 추가해 비디오마다 KF 상태를 지웁니다.

**config와 스크립트**

- `configs/samurai/sam2.1_hiera_{t,s,b+,l}.yaml`에 `motion_model: cv`(기본값, 원본 유지)와 하이퍼파라미터를 추가했습니다.
- `scripts/main_inference.py` 등에 `--motion_model` 옵션을 추가했습니다.
- 실험 도구: `synthetic_motion_eval.py`(CPU 합성 궤적), `motion_ablation_report.py`, `motion_analysis.py`(KF 예측 오차, NIS, q_scale 지표), 테스트 514줄.

### 4.3 실험 설정

- LaSOT test 280개, SAM 2.1 Hiera-tiny, 첫 프레임 GT 박스, FP16.
- E0 = SAM 2.1, E1 = SAMURAI(CV), E2 = CA, E3 = 적응형 CV, E4 = 적응형 CA.
- 하이퍼파라미터는 과제 설명의 초기값이며 LaSOT에서 튜닝하지 않았습니다.
- 등가성: `cv` 모드가 기존 SAMURAI 결과와 5개 시퀀스, 15,126개 프레임 모두 비트 동일.

### 4.4 결과

**추적 성능 (LaSOT 280)**

| 실험 | 모델 | AUC | P | NP | ΔAUC vs E1 | 95% CI | Wilcoxon p | 좋아짐 / 나빠짐 | FPS |
|---|---|---:|---:|---:|---:|---|---:|---|---:|
| E0 | SAM 2.1 | 66.77 | 71.34 | 73.78 | −3.78 | [−5.31, −2.29] | 0.0002 | 59 / 104 | 72.9 |
| E1 | SAMURAI (CV) | 70.55 | 75.27 | 77.64 | – | – | – | – | 69.7 |
| E2 | CA | 70.22 | 74.92 | 77.37 | −0.33 | [−0.93, 0.26] | 0.52 | 35 / 45 | 69.4 |
| E3 | 적응형 CV | 70.33 | 75.12 | 77.39 | −0.22 | [−0.65, 0.11] | 0.45 | 19 / 28 | 69.1 |
| E4 | 적응형 CA | 69.89 | 74.66 | 76.99 | −0.66 | [−1.32, −0.11] | 0.47 | 39 / 40 | 69.2 |

E4는 bootstrap CI가 0을 벗어나지만 Wilcoxon은 유의하지 않습니다. 소수 시퀀스의 큰 변화가 평균을 끌어내린 것이며, 대부분 시퀀스는 변화가 없습니다.

**모션 예측 지표 (KF가 갱신 전에 예측한 박스 vs GT)**

| 실험 | 중심 오차(px) | 한 스텝 IoU | 스케일 오차 | 복구 시 중심 오차 | KF 리셋 / 1000 프레임 | q_scale > 1.05 비율 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 39.62 | 0.663 | 0.163 | 143.06 | 19.85 | – |
| E2 | 41.62 | 0.656 | 0.238 | 140.63 | 19.40 | 0 |
| E3 | 40.31 | 0.661 | 0.233 | 131.08 | 20.11 | 16.8% |
| E4 | 42.90 | 0.653 | 0.244 | 132.64 | 19.51 | 16.1% |

**속성별 결과**: 빠른 움직임(FM, 53개)에서도 ΔAUC는 −0.02 / −0.01 / −0.15로 변화가 없었습니다. 14개 LaSOT 속성 어디에서도 유의한 개선이 없었습니다.

**합성 실험 (CPU, 20개 시드 평균, 한 스텝 중심 오차 px, 낮을수록 좋음)**

| 시나리오 | cv | ca | adaptive_cv | adaptive_ca |
|---|---:|---:|---:|---:|
| 등속, 후반 | 1.96 | 2.19 | 1.90 | 2.14 |
| 등가속, 후반 | 2.47 | 2.20 | 2.48 | 2.14 |
| 속도 급변(40px) 이후 | 28.07 | **18.80** | 29.40 | 19.07 |
| 저신뢰 이상치 직후 | 81.86 | 91.59 | **38.74** | 45.94 |
| 가림 직후 | 4.93 | 10.80 | 4.75 | 10.43 |

**가설 판정**

| 가설 | 합성 실험 | LaSOT | 판정 |
|---|---|---|---|
| H1 CA가 예측 오차를 줄인다 | 등가속·급변에서는 지지 | 중심 오차 +1.98px(p=0.51), FM −0.01px | 기각 |
| H2 신뢰도 기반 R | 이상치 직후 오차 절반 | 중심 오차 +1.43px, AUC −0.22 | 기각 |
| H3 NIS 기반 Q | q_scale이 큰 점프에서만 오름 | FM AUC −0.01 | 기각 |
| H4 CA + 적응형 | – | AUC −0.66, FM −0.15 | 기각 |

### 4.5 왜 실패했나

1. **모션 예측이 추적 성능의 병목이 아닙니다.** SAMURAI에서 KF는 마스크 선택에 25%의 가중치로만 들어가고, 그것도 안정 프레임 15개가 쌓인 뒤에만 쓰입니다. KF 예측이 조금 좋아져도 고르는 마스크가 거의 바뀌지 않습니다. 실제로 E3는 280개 중 47개 시퀀스만 바뀌었습니다.
2. **관측 자체가 잡음이 큽니다.** KF가 관측하는 것은 마스크에서 뽑은 박스입니다. 변형이나 부분 가림 때 박스가 크게 흔들립니다. CA 모델은 이 흔들림을 "가속"으로 해석해 증폭합니다. 그래서 스케일 오차가 0.163에서 0.238로 커졌고, 가림 직후 오차가 두 배가 됐습니다(합성 4.93 → 10.80).
3. **신뢰도 신호가 이상치만 골라내지 못합니다.** 적응형 R은 신뢰도가 1보다 작은 **모든** 프레임에서 노이즈를 키웁니다. 평균 r_scale이 1.37이었으므로 정상 프레임의 관측까지 덜 믿게 됐습니다. 신뢰도로 쓴 predicted IoU × sigmoid(object score)는 보정된 확률이 아닙니다.
4. **NIS 가정이 맞지 않습니다.** 카이제곱 문턱(9.49)은 가우시안 잔차를 가정하지만, 마스크 박스의 오차는 가우시안이 아닙니다. 원본 노이즈 수준에서는 NIS가 문턱을 거의 넘지 않아, 큰 점프에서만 반응했습니다.
5. **폐루프 효과**: 마스크 선택 하나가 바뀌면 이후 궤적 전체가 바뀝니다. 그래서 시퀀스별 변화는 양방향으로 큽니다(예: turtle-8 −42.6, gorilla-4 +43.0). 평균 효과는 0 근처인데 분산만 커집니다.
6. **튜닝하지 않은 초기값**: 검증셋이 없어 하이퍼파라미터를 조정하지 않았습니다. 다만 위 원인 1~4를 보면 튜닝만으로 큰 이득이 나올 가능성은 낮습니다.

### 4.6 교훈

- "모션 모델이 더 정교하면 추적이 좋아진다"는 직관은 SAMURAI 구조에서 성립하지 않았습니다. KF의 역할이 제한적이고, 실패의 원인이 모션 예측이 아니라 **마스크 후보와 메모리**에 있다는 점이 이후 VOS 갈래로 넘어간 이유입니다.

---

## 5. 브랜치 3: `research/memory-bank-analysis` — SAMURAI 메모리 선택은 정말 메모리를 깨끗하게 하는가

### 5.1 목적과 연구 질문

SAMURAI 논문은 모션 인식 메모리 선택이 **메모리 오염**(틀린 프레임이 메모리에 들어가 이후 예측을 망치는 것)을 줄인다고 주장합니다. 이 주장을 메모리 텐서 수준에서 직접 측정했습니다.

- RQ1 SAMURAI가 고른 메모리와 버린 메모리는 어떻게 다른가?
- RQ2 가림과 추적 실패 전후에 메모리 표현은 어떻게 변하는가?
- RQ3 SAMURAI의 객체 표현이 SAM 2보다 시간적으로 일관적인가?
- RQ4 선택 점수는 메모리의 실제(GT) 품질과 얼마나 관련 있는가?
- RQ5 모션 인식 선택이 저품질 메모리 사용을 줄이는가?

### 5.2 수정 내용 (커밋 `c347432`, `0588cec`; 모델 코드 무수정)

- `experiments/memory_bank_analysis/`를 새로 만들었습니다. 이후 VOS 브랜치는 모두 이 디렉터리 위에 쌓입니다.
- **로깅**: 프레임별 출력 dict를 `TracedDict`(dict 하위 클래스)로 감쌌습니다. `_prepare_memory_conditioned_features(q)`가 실행되는 동안 어떤 프레임의 `maskmem_features`, `obj_ptr`, `best_iou_score`를 읽었는지 기록합니다. 그래서 "질의 q가 실제로 어떤 메모리를 썼는가"를 정확히 알 수 있습니다.
- **feature 추출**: 메모리 feature(64×64×64)를 전체 평균(GAP), 마스크 가중 평균(MGAP), object pointer(256차원)로 요약했습니다.
- **분해 실험**: SAMURAI의 변경을 하나씩 더한 4개 모델을 비교했습니다.
  1. SAM 2.1 (object threshold 0)
  2. \+ object threshold −1 (`sam2_objthr_m1`, 숨은 차이를 분리하기 위해 추가한 대조군)
  3. \+ KF 마스크 선택 (= motion-only, 메모리 선택만 SAM 2 규칙)
  4. \+ 모션 인식 메모리 선택 (= SAMURAI)
- 규모: 모델당 27,942개 객체-프레임, 128만 개 질의-메모리 쌍(총 510만 쌍).
- 검증: 로깅을 켜도 출력이 비트 동일, 단위 테스트 13개 통과.

### 5.3 결과

**J&F (객체 평균)**

| 모델 | DAVIS J&F | MOSE J&F |
|---|---:|---:|
| SAM 2.1 | 89.72 | 77.85 |
| \+ obj threshold −1 | 90.00 | 75.13 |
| \+ KF 마스크 선택 (motion-only) | 89.96 | 75.21 |
| \+ 메모리 선택 (= SAMURAI) | 88.94 | 75.74 |

**단계별 효과 (비디오 단위 paired 차이)**

| 단계 | DAVIS | MOSE |
|---|---|---|
| obj threshold −1 | +0.18 (p=0.74) | **−3.41 (p=1e-4)** |
| KF 마스크 선택 | −0.06 (p=0.09) | +0.14 (p=0.80) |
| 메모리 선택 | −0.41 (p=0.94) | −0.15 (p=0.89) |
| SAMURAI − SAM 2.1 전체 | −0.29 (p=0.04) | **−3.43 (p=0.001)** |

**메모리 오염 (사용된 메모리 중 GT IoU < 0.3 비율, MOSE, 조건 프레임 제외)**

| 모델 | 오염률 | 물체 없는 프레임의 메모리 사용 | 실패 직전 5개 질의 | 복구 구간 |
|---|---:|---:|---:|---:|
| SAM 2.1 | 11.6% | 15.2% | 20.3% | 36.6% |
| motion-only | 10.9% | 15.2% | 22.9% | 36.6% |
| SAMURAI | **8.9%** | **7.7%** | **15.7%** | **24.8%** |

**선택 점수와 실제 품질의 관계 (Spearman ρ, GT IoU 대비)**

| 점수 | DAVIS (전체 / 객체 내 중앙값) | MOSE | 사용 가능 비율 |
|---|---|---|---|
| predicted IoU | 0.91 / 0.73 | 0.80 / 0.63 | 100% |
| object score | 0.43 / 0.22 | 0.54 / 0.34 | 100% |
| KF score | 0.23 / 0.09 | 0.27 / 0.14 | 74% / 66% |

### 5.4 발견

1. **SAMURAI의 메모리 선택은 설계 의도대로 오염을 줄입니다.** 특히 실패 직전과 복구 구간에서 3분의 1 가까이 줄었고, 물체가 없는 프레임의 메모리 사용은 절반이 됐습니다.
2. **그런데 J&F는 오르지 않았습니다.** 메모리 선택 단계의 효과는 −0.15 ~ −0.41로 유의하지 않습니다.
3. **MOSE에서 SAMURAI가 SAM 2.1보다 3.4점 낮은 이유는 메모리 선택이 아니라 object threshold −1입니다.** 문턱을 낮추면 물체가 사라진 뒤에도 마스크를 계속 냅니다. GT에 물체가 없는 프레임에서 "올바르게 빈 마스크"를 낸 비율이 78.8%에서 55.9%로 떨어졌습니다. MOSE는 물체가 사라지는 프레임이 15%로 많고, DAVIS는 거의 없습니다.
4. **"달라붙는 오염"(sticky contamination)**: SAM 2 규칙에서는 어떤 메모리도 최대 6개 질의에만 쓰입니다. SAMURAI는 통과한 메모리를 오래 유지하므로, 확신하며 틀린 메모리가 **최대 39개 질의** 동안 남습니다. MOSE에서 SAMURAI가 받아들인 저품질 메모리의 12.9%가 6프레임 이후에도 쓰였습니다.
5. **사례 (DAVIS lab-coat, −12.6)**: 세 모델 모두 12~14프레임에 옆의 다른 휴대폰으로 넘어갑니다. SAM 2는 6프레임 뒤 틀린 메모리가 창에서 빠져 복구합니다. SAMURAI는 맞는 프레임 1~11을 predicted IoU 0.34~0.49 때문에 하나도 받아들이지 않았고, 틀린 프레임 12~14(predicted IoU 0.51~0.85)는 받아들여 계속 유지했습니다. 결국 끝까지 엉뚱한 물체를 따라갑니다.
6. **feature 공간에서는 모델 간 차이가 보이지 않습니다.** t-SNE에서 네 모델이 완전히 섞여 있고, drift 차이는 cosine 0.02 이하입니다. GAP는 장면 정보가 지배해 객체를 구별하지 못하고(MOSE silhouette ≈ 0), MGAP가 더 낫습니다(0.19~0.46).

### 5.5 왜 깨끗한 메모리가 J&F로 이어지지 않았나

1. **object pointer는 선택되지 않습니다.** 어텐션의 다른 입력인 pointer는 두 모델이 똑같이 최근 15개를 씁니다.
2. **조건 프레임과 q-1은 항상 들어갑니다.** 가장 영향이 큰 메모리는 선택 규칙과 무관합니다.
3. **predicted IoU로 거르면 두 방향으로 틀립니다.** 작거나 얇은 물체의 맞는 메모리는 점수가 낮아 버려지고, 확신하며 틀린 메모리는 통과해 오래 남습니다.
4. **DAVIS에서는 SAM 2 규칙의 오염 자체가 이미 낮습니다**(3.6%).

### 5.6 이후 브랜치로 이어진 질문

"메모리를 **완벽하게** 고르면 얼마나 좋아지는가?" 이 상한이 작다면 메모리 선택은 노력할 가치가 없습니다. 그래서 다음 브랜치에서 GT Oracle을 만들었습니다.

---

## 6. 브랜치 4: `research/oracle-memsel` — 메모리 선택의 상한

### 6.1 목적

GT를 보고 나쁜 메모리를 빼는 **Oracle**로, 메모리 선택을 개선해서 얻을 수 있는 최대 이득을 측정합니다.

### 6.2 수정 내용 (커밋 `f11e243`, +2147줄)

- **`utils/oracle_selection.py` (`OracleMemorySelector`, 330줄)**
  - 판정: `_run_single_frame_inference`를 감싸 프레임 출력 직후 예측 마스크와 GT의 IoU를 잽니다. 저해상도 예측을 원본 해상도로 보간하고 void(255) 영역을 뺍니다. GT에 물체가 없으면 예측도 비어 있어야 good입니다.
  - 선택: `_prepare_memory_conditioned_features`를 줄 단위로 복사하고 선택 조건에 `is_good(q, i)`만 추가했습니다(바꾼 줄에 `# ORACLE` 표시). 예측기 인스턴스에만 덮어씌우므로 `sam2/`는 그대로입니다.
  - 옵션: 문턱 τ, SAMURAI 규칙 또는 SAM 2 규칙 위에 적용, obj_ptr도 함께 거르기, 최대 나이 제한.
- `run_inference.py`, `memory_logger.py`: Oracle 변형 실행과 프레임별 good 여부, 온라인 GT IoU 기록.
- `configs/oracle_full.yaml`: 11개 변형. sam2, samurai, samurai_objthr0, Oracle(SAMURAI 규칙 / SAM 2 규칙) × τ 0.1/0.3/0.5, pointer 포함, objthr0 + Oracle.
- 검증: τ를 끄면 비트 동일, CPU 단위 테스트, bad 메모리 사용 0회 확인.

### 6.3 결과 (MOSE 150, 객체 평균 J&F)

| 변형 | J&F | 기준 대비 paired 차이 |
|---|---:|---|
| sam2 | 77.85 | – |
| samurai (obj −1) | 75.74 | sam2 대비 −3.43 |
| samurai_objthr0 | 77.76 | samurai 대비 +2.96 (p<0.001) |
| Oracle sam2 τ0.1 / 0.3 / 0.5 | 80.15 / 80.12 / 80.27 | sam2 대비 +2.08 / +1.83 / **+2.21** (모두 p<0.001; τ0.5는 68 좋아짐 / 24 나빠짐) |
| Oracle samurai(obj −1) τ0.5 | 77.30 | samurai 대비 +1.14, 그러나 sam2 대비 **−2.29** |
| Oracle samurai_objthr0 τ0.5 | 79.84 | objthr0 대비 +2.08 (p<0.001) |
| Oracle samurai τ0.5 + pointer도 거르기 | 78.18 | samurai 대비 +2.09 (p<0.001), 그래도 sam2 대비 −1.34 (n.s.) |

DAVIS는 모든 변형이 88.9~90.0 범위로 거의 차이가 없었습니다.

### 6.4 해석

- **메모리 선택의 상한은 약 +2점입니다** (MOSE).
- τ에 둔감합니다. "치명적으로 틀린 프레임만 빼도" 이득이 대부분 나옵니다.
- **SAMURAI 원본(obj −1)에 Oracle을 붙여도 SAM 2.1보다 낮습니다.** 메모리를 완벽하게 골라도 object threshold 문제는 해결되지 않습니다. 그래서 이후 실험의 SAMURAI 기준은 objthr0(문턱을 0으로 되돌린 SAMURAI)으로 바꿨습니다.
- SAM 2 규칙 위의 Oracle(80.27)이 SAMURAI 규칙 위의 Oracle(79.84)보다 약간 높습니다. 선택이 정확하면 SAMURAI의 메모리 규칙은 이점이 없습니다.

### 6.5 이 브랜치의 의미

개선 시도가 아니라 상한 측정입니다. 상한(+2)이 있으므로 GT 없이 그 일부를 회복하는 규칙을 찾는 것이 다음 단계가 됐습니다.

---

## 7. 브랜치 5: `research/samurai-threshold-sweep` — 메모리 필터 임계값 조정

### 7.1 가설

SAMURAI 메모리 필터의 두 임계값이 최적이 아닐 수 있습니다.

- `memory_bank_iou_threshold` (기본 0.5): 높이면 더 확실한 메모리만 들어간다.
- `stable_ious_threshold` (기본 0.3): KF가 "안정"으로 판단하는 기준. 바꾸면 KF가 마스크 선택에 관여하는 구간이 달라진다.

### 7.2 수정 내용 (커밋 `e50831a`)

- **코드 변경 없음.** config의 hydra override(`++model.<파라미터>=값`)만 바꿨습니다.
- `configs/threshold_sweep_full.yaml`: SAMURAI 원본에서 파라미터 하나만 바꾼 12개 변형.
  - memory IoU: 0, 0.3, 0.7, 0.8, 0.9, 0.95
  - stable IoU: 0, 0.1, 0.5, 0.7, 0.8, 0.9
- `oracle_summary.py`: 메모리 나이, KF 안정 프레임 비율 집계 추가. 실행 규모는 2340 run입니다.

### 7.3 결과 (SAMURAI 원본 대비, 비디오 단위 paired 차이)

| 변형 | DAVIS | MOSE |
|---|---|---|
| memiou 0 | +0.42 (p=0.72) | −0.03 (p=0.21) |
| memiou 0.3 | +0.43 (p=1.0) | −0.11 (p=0.74) |
| memiou 0.7 | +0.06 | +0.08 (p=0.49) |
| memiou 0.8 | −0.03 | +0.32 (p=0.41) |
| memiou 0.9 | −0.18 | **−0.76 (p=0.014)** |
| memiou 0.95 | −0.14 | **−2.45 (p<0.001)** |
| stable 0 ~ 0.9 | +0.03 ~ +0.05 | −0.12 ~ +0.02 |

### 7.4 왜 실패했나

1. **predicted IoU는 나쁜 메모리를 가려내는 신호로 약합니다.** 임계값을 0.95까지 올려도 치명적 오염(GT IoU < 0.1인 메모리 비율, 약 6.4%)은 줄지 않았습니다. 확신하며 틀린 프레임은 predicted IoU가 높아 그대로 통과합니다.
2. **대신 메모리가 오래됩니다.** 쓸 수 있는 프레임이 줄어 메모리 평균 나이가 5.3에서 10.5프레임으로 늘었고, 최근 위치·모양 정보를 잃어 성능이 떨어졌습니다.
3. **KF 안정 임계값은 거의 영향이 없습니다.** 안정 프레임 비율이 77%에서 23%까지 크게 바뀌었는데 J&F 변화는 ±0.12 이내였습니다. SAMURAI의 KF는 성능의 주요 요인이 아닙니다. 이는 브랜치 2의 LaSOT 결과와 같은 결론입니다.

---

## 8. 브랜치 6: `research/objectscoresweep` — 더 나은 신호 찾기와 object score 게이트

### 8.1 목적

predicted IoU가 약한 신호라면, **GT 없이 계산할 수 있는 다른 신호** 중 나쁜 메모리를 잘 구별하는 것이 있는지 먼저 오프라인으로 찾고(Phase 0), 가장 좋은 신호로 메모리 필터를 걸어 봅니다.

### 8.2 수정 내용 (커밋 `d429eb9`)

- **`scripts/feature_signal_analysis.py`** (Phase 0, 추론 없이 기존 로그만 사용)
  - 라벨: 치명적 메모리 = GT IoU < 0.1, 또는 GT에 물체가 없는데 예측이 있음.
  - 대상: SAMURAI 필터를 통과한 프레임.
  - 신호 (모두 인과적, 프레임 t 이하의 정보만 사용): predicted IoU, object score, KF score, 그리고 MGAP, GAP, obj_ptr 각각에 대해 조건 프레임(anchor) / 신뢰 프레임 EMA(proto) / 직전 프레임(prev)과의 cosine. 로지스틱 회귀 결합은 비디오 단위 GroupKFold로 평가했습니다.
- **`configs/objscore_sweep_full.yaml`**: objthr0 SAMURAI에서 `memory_bank_obj_score_threshold`를 0~6으로 바꾼 변형(1440 run). 코드 변경 없이 config override만 사용했습니다.

### 8.3 Phase 0 결과 (MOSE, 필터 통과 프레임)

| 신호 | AUROC | 좋은 프레임 5% 오탐일 때 회수율 |
|---|---:|---:|
| predicted IoU (SAMURAI가 쓰는 신호) | 0.59 | 12% |
| **object score** | **0.78** | **34%** |
| KF score | 0.54 | 11% |
| anchor MGAP | 0.75 | 8% |
| proto MGAP / prev MGAP | 0.65 / 0.60 | 16% / 13% |
| anchor obj_ptr | 0.47 | 5% |
| 로지스틱 결합 | 0.78~0.81 | 27~33% |

- SAMURAI가 실제로 쓰는 predicted IoU는 거의 무작위 수준입니다.
- 최선 신호인 object score도 치명적 프레임의 3분의 1만 잡습니다. 모든 신호를 결합해도 나아지지 않습니다.
- 치명적 프레임의 39%가 "GT에 물체가 없는데 예측이 있는" 경우였습니다.

### 8.4 object score 게이트 결과 (objthr0 대비, MOSE)

| 문턱 | J&F (객체 평균) | paired 차이 | 치명적 오염 (GT IoU < 0.1) | 메모리 평균 나이 |
|---|---:|---|---:|---:|
| 0 (기준) | 77.76 | – | 6.6% | 5.7 |
| 1 | 77.97 | +0.46 (p=0.20) | | |
| 2 | 78.02 | +0.42 (p=0.37) | | |
| 3 | 77.82 | +0.31 (p=0.90) | | |
| 4 | 78.07 | **+0.48 (p=0.60)** | 4.7% | 7.9 |
| 5 | 76.97 | −0.30 (p=0.044) | | |
| 6 | 76.57 | −0.94 (p=0.023) | 4.3% | 9.6 |

- 문턱 4의 SAMURAI(78.07)는 sam2(77.85)와 paired +0.00으로 같습니다.
- DAVIS는 문턱 3까지 변화가 없고, 그 이상에서는 −0.3 하락합니다.

### 8.5 왜 실패했나

1. **오염 감소와 메모리 노화가 상쇄됩니다.** 문턱을 올리면 치명적 오염은 6.6%에서 4.3%로 줄지만, SAMURAI가 빠진 자리를 **더 오래된 프레임으로 채우기(backfill)** 때문에 메모리 나이가 5.7에서 9.6으로 늘어납니다.
2. **최선 신호도 약합니다.** 회수율 34%면 치명적 프레임의 3분의 2는 그대로 통과합니다.
3. **오염률은 J&F를 잘 설명하지 못합니다.** 브랜치 3에서처럼 오염을 줄여도 성능은 오르지 않는 패턴이 반복됐습니다.

---

## 9. 브랜치 7: `research/gated-memsel` — GT 없는 게이트로 메모리 고르기

### 9.1 목적

메모리 Oracle(브랜치 4)의 판정 기준인 GT IoU를 **모델 자신의 출력**으로 바꾼 실전 버전입니다. Oracle에서 쓴 선택 구조(backfill 여부, pointer 처리)는 그대로 두고 "나쁜 프레임 판정"만 GT-free 신호로 바꿨습니다.

### 9.2 수정 내용 (커밋 `c6113c8`, +2334줄)

- **`utils/gated_selection.py` (`GatedMemorySelector`)**
  - `OracleMemorySelector`를 상속하고 판정 함수만 바꿨습니다.
  - `set_target`이 GT를 버리게 해서 판정에 GT가 들어갈 수 없게 했습니다.
  - **object gate**: 0 < object score < 문턱이면 bad. 모델이 "물체 없음"(score ≤ 0)이라고 예측한 프레임은 유지합니다(`keep_empty`). 변형 `dropempty`는 `keep_empty`를 꺼서, 모델이 "물체 없음"이라고 한 프레임(score ≤ 0)도 문턱 미만이면 버립니다.
  - **anchor gate**: 메모리 MGAP와 조건 프레임 MGAP의 cosine이 문턱 미만이면 bad.
  - 문턱은 Phase 0에서 미리 정했고 J&F로 튜닝하지 않았습니다. obj 4는 좋은 프레임의 약 8%를 거부하고 치명적 프레임의 약 50%를 회수하는 지점입니다.
- **`utils/oracle_selection.py` 확장**
  - `backfill=False`: bad 프레임을 빼고 빈자리를 오래된 프레임으로 채우지 않음.
  - `protect_recent`: q-1은 판정과 무관하게 항상 유지. SAMURAI도 q-1을 강제로 넣기 때문에 같은 조건을 맞추는 옵션입니다.
- 1차 실험 `gated_memsel_full.yaml` (2160 run), 2차 실험 `gated_memsel_pr_full.yaml` (q-1 보호, 1260 run).
- 검증: inert gate 3종 비트 동일, active gate에서 bad 메모리 사용 0회, CPU 테스트 15개 통과. 2차의 "SAMURAI 규칙 + obj 4 + backfill + q-1 보호"가 브랜치 6의 objgate_4와 J&F까지 같음을 확인했습니다.

### 9.3 결과 (MOSE, sam2 대비 비디오 단위 paired 차이)

**1차 (q-1도 제거 가능)**

| 변형 | J&F | sam2 대비 |
|---|---:|---|
| Oracle sam2 τ0.5 no-backfill (같은 정책의 상한) | 79.57 | +1.37 (p=0.001) |
| gate obj 2 | 76.87 | −0.77 (p=0.046) |
| gate obj 4 | 75.12 | −2.78 (p<0.001) |
| gate obj 4 + backfill | 76.50 | −1.73 (p=0.036) |
| gate obj 4 dropempty | 73.02 | −5.89 (p<0.001) |
| gate obj 4 + pointer | 74.49 | −2.89 (p=0.001) |
| gate anchor 0.4 | 75.00 | −4.98 (p<0.001) |
| gate obj 4 + anchor 0.4 | 73.11 | **−6.52** (p<0.001) |
| gate samurai obj 4 (+ backfill) | 74.60 (76.11) | −3.61 (−2.42) |

**2차 (q-1 항상 유지)**

| 변형 | J&F | sam2 대비 |
|---|---:|---|
| Oracle sam2 no-backfill + q-1 보호 (상한) | 78.50 | **+0.56** (p=0.009) |
| gate obj 2 | 77.78 | +0.18 (p=0.85) |
| gate obj 4 | 77.86 | +0.12 (p=0.38) |
| **gate obj 4 + backfill** | 78.14 | **+0.53** (p=0.53, 44 좋아짐 / 43 나빠짐) |
| gate anchor 0.4 | 77.53 | −0.44 (p=0.079) |
| gate samurai obj 4 + backfill | 78.04 | −0.06 (p=0.67) |

### 9.4 왜 실패했나

1. **1차 실패의 원인은 q-1 제거입니다.** 1차 게이트는 질의의 약 15%에서 직전 프레임을 제거했고, 쓸 수 있는 메모리가 0개인 질의가 3.5~9% 생겼습니다. 직전 프레임은 위치와 모양 정보가 가장 정확한 메모리입니다. 틀렸을 가능성이 있어도 빼는 손해가 넣는 손해보다 큽니다.
2. **anchor gate는 정상 프레임을 대량으로 거부합니다.** 물체의 외형이 첫 프레임과 달라지는 것은 정상인데(자세, 크기, 조명 변화), cosine 기준은 이를 "나쁜 프레임"으로 판단합니다.
3. **2차에서는 상한 자체가 작아집니다.** q-1을 지키면 Oracle 상한이 +1.37에서 +0.56으로 줄어듭니다. 메모리 Oracle 이득의 상당 부분이 "틀린 q-1을 빼는 데"서 나왔기 때문입니다.
4. **결국 메모리 쪽은 구조적인 딜레마입니다.** 개선 여지는 대부분 "틀린 q-1"에 있는데, 틀린 q-1을 GT 없이 정밀하게 찾을 신호가 없습니다(Phase 0 회수율 약 30%). 오탐으로 맞는 q-1을 빼면 손해가 훨씬 큽니다. 최선 게이트(+0.53)는 줄어든 상한(+0.56)의 대부분을 회복했지만, 그 상한 자체가 작아 유의하지 않습니다.

### 9.5 메모리 갈래 소결 (브랜치 3~7)

| 실험 | 결과 (MOSE) | 한 줄 결론 |
|---|---|---|
| 메모리 분석 | 오염 감소, J&F 변화 없음 | SAMURAI의 MOSE 손실은 object threshold 탓 |
| 메모리 Oracle | +2.2 (p<0.001) | 상한은 약 2점 |
| 임계값 sweep | 유의한 개선 없음, 0.9 이상 하락 | predicted IoU는 나쁜 메모리 신호로 약함 |
| Phase 0 | 최선 신호 object score, 회수율 34% | 치명적 프레임의 3분의 1만 잡힘 |
| object score 게이트 | +0.48 (p=0.60) | 오염 감소와 메모리 노화가 상쇄 |
| gate 1차 | −0.8 ~ −6.5 | q-1을 빼면 크게 손해 |
| gate 2차 | +0.53 (p=0.53), 상한 +0.56 | q-1을 지키면 상한 자체가 작음 |

메모리 쪽은 상한이 작고, 그 상한의 대부분이 GT 없이 판별하기 어려운 q-1에 걸려 있습니다. 그래서 **마스크 후보 선택 쪽으로 전환**했습니다.

---

## 10. 브랜치 8: `research/mask-oracle` — 마스크 후보 선택

> `research/gated-memsel`(c6113c8)에서 만든 브랜치입니다. 실험 코드와 결과는 커밋 `e2da5ff`("Mask-candidate selection: oracle, alpha sweep, learned ranker, report analysis")에 있습니다. 결과 요약은 `results/mask_oracle_full/metrics/maskoracle_summary.md`, `mask_choice_summary.md`, `results/mask_ranker_eval/metrics/ranker_summary.md`, 학습한 랭커와 검증 리포트는 `results/mask_ranker_train*/`에 있습니다.

### 10.1 목적

디코더는 프레임마다 후보 마스크 3개를 냅니다. 이 중 무엇을 고르느냐는 매 프레임 일어나고, 고른 마스크가 메모리로 들어가 이후 프레임에 누적됩니다. 그래서 메모리 선택보다 영향이 클 수 있습니다.

### 10.2 수정 내용

- **`utils/mask_choice.py` (`MaskChoiceSelector`)**
  - `inspect.getsource`로 `_forward_sam_heads`의 소스를 가져와, 후보를 고르는 `argmax` 4줄(SAMURAI의 init, warmup, stable 단계와 SAM 2)만 hook 호출로 바꾼 뒤 원래 모듈의 전역 환경에서 다시 컴파일해 인스턴스에 붙였습니다. 각 줄이 정확히 한 번 바뀌었는지 assert로 확인합니다.
  - hook은 **후보 번호만** 돌려줍니다. 출력 마스크, 메모리 인코딩, object pointer, KF 업데이트는 원래 코드가 그 선택을 따라 처리하므로 선택 변경의 효과가 이후 프레임까지 정확히 전파됩니다.
  - 모드: observe(원래 선택 유지, 후보별 점수와 GT IoU 기록, 원본과 비트 동일), oracle(GT 최선 후보), ranker(학습 모델).
  - 후보별 특징 25개(`candidate_features`)와 외형 특징 6개(`appearance_features`)를 계산합니다.
- **`utils/mask_ranker.py`**: sklearn HistGradientBoosting 기반 랭커 4종. 절대 GT IoU 회귀, 프레임 평균 대비 회귀, 최선 후보 분류, pairwise(후보 쌍 비교, IoU 차이로 가중).
- **`scripts/train_mask_ranker.py`**: 비디오 단위 20% 검증 분할, 모델과 margin(0~0.2) 선택, 전체 재학습, permutation importance.
- 학습 데이터: 평가셋과 겹치지 않는 MOSE train 300개 + DAVIS train 60개(1440 run, 261,124 프레임-후보 묶음). 외형 특징 수집 720 run.
- 보고서용 분석 스크립트 3개(`report_analysis.py`, `report_qualitative.py`, `report_figures.py`).

### 10.3 결과

**마스크 Oracle과 고정 α sweep (1620 run)**

| 변형 | MOSE J&F | paired 차이 |
|---|---:|---|
| samurai_objthr0 (α=0.25) | 77.76 | – |
| 마스크 Oracle (SAMURAI) | 83.15 | **+4.61** (131 좋아짐 / 5 나빠짐, p<0.001) |
| 마스크 Oracle (sam2) | 83.62 | sam2 대비 **+4.99** (131 / 5) |
| α = 0 ~ 0.25 | 77.69 ~ 77.76 | 차이 없음 |
| α = 1.0 (KF만) | 75.85 | −1.62 |

- DAVIS 마스크 Oracle은 91.32로 +2.4입니다.
- 마스크 선택의 상한(+5)은 메모리 선택(+2)의 2배 이상입니다.
- 어떤 α도 sam2(α 없음, 77.85)보다 낫지 않습니다. KF 모션 점수는 후보 선택에 평균적으로 도움이 되지 않습니다.

**단계별 통계 (SAMURAI objthr0, MOSE)**

- 프레임의 57%가 stable, 34%가 warmup 단계입니다.
- regret(최선 후보 GT IoU − 고른 후보 GT IoU)은 **warmup이 0.034로 가장 큽니다**. warmup은 α가 적용되지 않는 구간입니다.
- 원래 선택이 GT 최선인 비율은 65%입니다.

**적응형 α 반사실 분석**

- 프레임마다 최적 α를 고를 수 있어도 Oracle 이득의 **29%**(MOSE)만 회복합니다(DAVIS 45%).
- GT 최선 후보가 어떤 α로든 선택 가능한 프레임은 74%뿐입니다. 나머지는 두 점수의 어떤 가중합으로도 닿지 않습니다.

**학습 랭커**

| 항목 | 값 |
|---|---|
| 학습 데이터 안에서 회복한 Oracle 격차 | 46~55% |
| 처음 보는 검증 비디오에서 회복 | 기본 특징 3.1%, 외형 특징 추가 2.6% |
| margin 0(항상 랭커의 1위 선택) | 절대 회귀 −11.4% (오히려 악화) |
| 특징 중요도 | predicted IoU 0.0046, 나머지는 모두 0.0006 이하 |
| 실제 J&F (r0, pairwise, margin 0.1) | SAMURAI 77.76 → 77.47 (paired −0.07, p=0.25, 55 / 63), sam2 77.85 → 78.11 (+0.39, p=0.29, 50 / 71) |

### 10.4 왜 실패했나: 진단 4가지

1. **이득이 소수 프레임에 몰려 있습니다.** Oracle 이득의 66%가 상위 5% 프레임에서, 84%가 상위 10%에서 나옵니다. 약 60%의 프레임은 이득이 0입니다. 개선하려면 드문 결정적 프레임을 정확히 찾아 바꾸고, 나머지 95%는 건드리지 않아야 합니다.
2. **디코더의 IoU 예측이 바로 그 프레임에서 틀립니다.** 후보 간 GT 차이가 0.3을 넘는(선택이 중요한) 프레임에서도 predicted IoU 1위가 정답인 비율은 MOSE 67~68%, DAVIS 77%입니다.
3. **실패는 "비슷하게 생긴 다른 개체"를 고르는 형태입니다.** 이득이 큰 프레임을 GPU로 다시 추론해 후보를 그려 보면, 모델은 따라가던 토끼 대신 옆의 토끼, 따라가던 판다 대신 다른 판다를 고릅니다. 정답 후보의 predicted IoU는 0.000~0.001, 고른 틀린 후보는 0.78~0.99입니다. MOSE의 큰 손해 프레임(이득 > 0.3) 가운데 43%가 GT IoU < 0.1인 후보를 고른 경우였습니다.
4. **틀린 프레임을 찾는 것 자체가 어렵습니다.** "원래 선택이 0.2 이상 틀린 프레임" 탐지기는 AUROC 0.92로 좋아 보이지만, 양성이 3%뿐이라 재현율 35%에서 precision이 20%입니다. 바꾸자고 한 다섯 번 중 네 번은 멀쩡한 프레임을 망칩니다.

학습 랭커가 학습 데이터에서는 잘 맞히고 새 비디오에서 실패한 것은, 입력 특징에 "어느 개체가 맞는가"를 가릴 정보가 없어 비디오별 특성을 외운 결과로 해석됩니다. 학습 방식(회귀, 분류, pairwise), margin, 특징 추가를 바꿔도 결과가 같았습니다. DAgger는 검증 성능 자체가 0에 가까워 진행하지 않았습니다.

---

## 11. 종합: 왜 모든 시도가 실패했나

### 11.1 원인 1 — 신호의 부족: 모델의 점수는 실패하는 순간에 틀린다

모든 GT-free 방법은 모델 자신이 내는 점수에 의존합니다. 그런데 브랜치마다 같은 현상이 반복됐습니다.

| 점수 | 증거 | 브랜치 |
|---|---|---|
| predicted IoU | 치명적 메모리 구별 AUROC 0.59. 정답 후보를 0.000으로, 틀린 개체를 0.93으로 평가 | 6, 8 |
| object score | 최선 신호지만 회수율 34% | 6 |
| KF score | GT IoU와 ρ ≈ 0.25, 프레임의 30%에서 정의되지 않음. 일관되게 추적된 방해물도 보상 | 3 |
| 마스크 신뢰도(적응형 KF) | 이상치만이 아니라 모든 프레임의 노이즈를 키움 | 2 |
| feature 유사도 | 외형이 바뀐 정상 프레임과 틀린 프레임을 구별 못 함 | 3, 6, 7, 8 |

핵심은 **"확신하며 틀린다"**는 것입니다. 실패의 대표 형태는 비슷하게 생긴 다른 개체로 넘어가는 것인데, 그 순간 모델은 틀린 개체에 높은 점수를 줍니다. 점수를 어떤 규칙이나 학습으로 조합해도 이 정보가 없으면 고칠 수 없습니다.

### 11.2 원인 2 — 상쇄되는 트레이드오프

| 개선하려던 것 | 함께 생긴 손해 | 브랜치 |
|---|---|---|
| 메모리 오염 감소 | 메모리가 오래됨(나이 5.7 → 9.6 ~ 10.5) | 5, 6 |
| 틀린 q-1 제거 | 맞는 q-1까지 제거, 빈 메모리 | 7 |
| 확실한 메모리만 유지 | 틀린 메모리가 오래 달라붙음(최대 39개 질의) | 3 |
| 모션의 가속 반영 | 관측 잡음 증폭, 가림 직후 오차 2배 | 2 |
| 나쁜 관측 덜 믿기 | 정상 관측도 덜 믿음 | 2 |

### 11.3 원인 3 — 개선 여지가 판별하기 어려운 곳에 몰려 있다

- 메모리 쪽 상한의 대부분은 q-1에 있습니다(q-1 보호 시 상한 +1.37 → +0.56).
- 마스크 쪽 상한의 66%는 상위 5% 프레임에 있습니다.
- 그 프레임들은 가림, 재등장, 비슷한 개체 근접처럼 모델 점수가 가장 불확실한 순간이고, SAMURAI의 KF가 아직 안정되지 않은 warmup 구간입니다.

### 11.4 원인 4 — 폐루프 효과와 평가의 한계

- 한 프레임의 선택이 메모리로 들어가 이후 전체 궤적을 바꿉니다. 그래서 작은 규칙 변화도 비디오별로는 ±30~40점씩 양방향으로 흔들리고(LaSOT turtle-8 −42.6 / gorilla-4 +43.0, MOSE 메모리 선택 −35 ~ +29), 평균 효과는 0 근처에 머물며 검정력이 낮아집니다.
- DAVIS는 대부분 변형이 88.5~90.0으로 포화돼 있습니다.

### 11.5 원인 5 — SAMURAI의 모션 장치 자체가 VOS에서 이점을 주지 않는다

- KF 마스크 선택의 효과: DAVIS −0.06, MOSE +0.14 (n.s.).
- α를 0~1로 바꿔도 sam2보다 나은 값이 없고, α=1이면 −1.62입니다.
- KF 안정 임계값을 크게 바꿔도 J&F는 ±0.12입니다.
- LaSOT에서 KF를 더 정교하게 만들어도 개선이 없었습니다.
- 그러니 KF 쪽을 튜닝하는 방향은 근본적으로 이득이 작습니다.

---

## 12. 그래도 얻은 것: 확인된 사실과 기여

1. **SAMURAI의 MOSE 성능 하락(−3.4)의 실제 원인을 규명했습니다.** 논문에 없는 config 차이(`min_obj_score_logits` −1)가 원인이고, 메모리 선택은 −0.2로 무관합니다.
2. **두 결정 지점의 상한을 정량화했습니다.** 메모리 +2.2, 마스크 +4.6~5.0(MOSE, 150개 중 131개 비디오 개선).
3. **SAMURAI 메모리 선택의 실제 효과를 메모리 텐서 수준에서 측정했습니다.** 오염은 줄지만(11.6% → 8.9%) J&F는 그대로이고, "달라붙는 오염"이라는 새로운 실패 유형을 찾았습니다.
4. **실패의 정체를 밝혔습니다.** 비슷한 개체로의 전환이며, 그 순간 모델 점수는 틀린 개체를 확신합니다.
5. **원본 코드를 고치지 않고 내부 결정만 바꾸는 재현 가능한 실험 틀을 만들었습니다.** 모든 변형에서 비트 동일성을 검증했고, 비디오 단위 paired 통계를 썼습니다.
6. **부정적 결과 자체가 근거를 가진 결론입니다.** "더 나은 선택 규칙이나 학습"이 아니라 "개체를 구별하는 새 신호"가 필요하다는 방향을 제시합니다.

---

## 13. 한계

- **모델 크기와 프롬프트가 제한적입니다.** LaSOT는 Hiera-tiny + 박스, VOS는 Base+ + 마스크만 썼습니다.
- **LaSOT 갈래는 하이퍼파라미터를 튜닝하지 않았습니다.** 검증셋이 없었기 때문입니다.
- **MOSE는 train split**을 평가에 썼습니다. 절대값은 낙관적일 수 있습니다.
- **DAVIS는 30개 비디오**라 검정력이 낮습니다.
- **두 갈래의 데이터가 다릅니다.** 모션 개선(LaSOT)과 메모리·마스크 개선(DAVIS/MOSE)을 같은 데이터에서 교차 검증하지 않았습니다.
- **랭커는 경량 모델(GBDT)과 수작업 특징만** 썼습니다. 큰 신경망 랭커나 디코더 미세조정은 시도하지 않았습니다.

---

## 14. 향후 방향

1. **개체를 구별하는 신호 추가**: 인스턴스 수준 임베딩(re-ID 계열), 조건 프레임 객체와 후보의 외형 대응을 학습한 특징.
2. **IoU head 재학습**: 비슷한 개체를 hard negative로 넣어 predicted IoU가 "다른 개체"에 낮은 점수를 주도록 학습합니다.
3. **object threshold의 데이터셋 적응**: 물체가 자주 사라지는 데이터(MOSE)에서는 0, 그렇지 않으면 −1처럼 존재 판단을 보정하는 방법.
4. **선택의 지연 판단**: 한 프레임에서 바로 확정하지 않고 몇 프레임 동안 후보 궤적을 유지한 뒤 고르는 방식(다중 가설 추적).
5. **메모리는 recency 상한과 결합**: SAMURAI처럼 오래 유지하되, 일정 나이를 넘으면 강제로 빼서 달라붙는 오염을 막는 규칙.

---

## 15. 이 문서로 보고서와 발표 자료를 만들 때의 안내

### 15.1 추천 이야기 흐름

1. **문제**: SAMURAI는 SAM 2에 모션 모델, 마스크 선택, 메모리 선택을 더했다. 이 셋을 더 개선할 수 있는가?
2. **시도 1 (모션)**: KF를 CA, 적응형으로 바꿨지만 LaSOT에서 효과가 없다. KF는 병목이 아니다.
3. **시도 2 (메모리)**: SAMURAI의 메모리 선택은 오염을 줄이지만 J&F는 그대로다. MOSE 손실의 진짜 원인은 숨은 config다. 상한은 +2이고, 임계값·게이트로는 회복하지 못한다.
4. **시도 3 (마스크)**: 상한은 +5로 더 크지만, α 조정과 학습 랭커로도 회복하지 못한다.
5. **진단**: 실패는 비슷한 개체로의 전환이고, 그 순간 모델 점수가 틀린 개체를 확신한다. 이득은 드문 프레임에 몰려 있고, 그 프레임을 찾을 수도 없다.
6. **결론**: 병목은 선택 규칙이 아니라 신호다.

### 15.2 혼동하기 쉬운 점

- **SAMURAI 기준선이 두 가지**입니다. `samurai`(원본, obj threshold −1, MOSE 75.74)와 `samurai_objthr0`(문턱 0, MOSE 77.76). 브랜치 5까지는 원본, 브랜치 6부터는 objthr0이 기준입니다.
- **LaSOT의 지표는 AUC, DAVIS/MOSE는 J&F**입니다. 서로 비교하면 안 됩니다.
- **객체 평균 J&F 차이와 비디오 단위 paired 차이는 값이 다릅니다**(예: 마스크 Oracle +5.39 vs +4.61). 통계 주장에는 paired 값을 쓰세요.
- **"150개 중 131개 개선"**에서 나머지는 나빠짐 5개, 변화 없음 14개입니다.
- `CA-Samurai` 브랜치는 이름과 달리 원본과 같은 커밋이며, 실제 CA 모델 구현은 `research/adaptive-motion-samurai`에 있습니다.

### 15.3 사용할 수 있는 그림 (`research/mask-oracle` 브랜치의 `docs/final/figures/`)

| 그림 | 내용 | 관련 브랜치 |
|---|---|---|
| fig01 | SAMURAI 파이프라인과 두 결정 지점 | 배경 |
| fig02 | 연구 흐름(상한 → 규칙 → 학습 → 진단) | 전체 |
| fig03 | 상한 대비 실제 개선 요약 | 전체 |
| fig04 | 메모리 Oracle 변형별 J&F | 4 |
| fig05 | 임계값 sweep | 5 |
| fig06 | Phase 0 신호 비교 | 6 |
| fig07 | object score 게이트 sweep | 6 |
| fig08 | gate 1차 vs 2차 | 7 |
| fig09 | α sweep과 마스크 Oracle | 8 |
| fig10 | 단계별 선택 통계 | 8 |
| fig11 | 적응형 α 상한 | 8 |
| fig12 | 비디오별 산점도(Oracle, 랭커) | 8 |
| fig13 | 이득 집중도 | 8 |
| fig14 | IoU head 진단 | 8 |
| fig15 | 랭커 오프라인 성능 | 8 |
| fig16 | 실패 탐지 ROC / PR | 8 |
| fig17 | 정성 사례(토끼, 판다) | 8 |
| fig18 | 특징 중요도 | 8 |

LaSOT 모션 갈래의 그림은 `research/adaptive-motion-samurai` 브랜치의 `experiment/results/motion_ablation/motion_tiny/figures/`에 있습니다(AUC, precision, 빠른 움직임, 가림, 모션 예측 오차, 박스 예측 궤적, q_scale·r_scale·NIS 시계열).

---

## 부록 A. 브랜치별 커밋과 주요 파일

| 브랜치 | 커밋 | 주요 파일 |
|---|---|---|
| SAMURAI_BM | 906a1e9 | `experiment/src/sambench/*`, `experiment/run_baseline.py`, `experiment/docs/CODE_ANALYSIS.md` |
| adaptive-motion-samurai | fe9ac26, 418243e | `sam2/sam2/utils/motion_models.py`, `sam2/sam2/modeling/sam2_base.py`, `configs/samurai/*.yaml`, `docs/motion_models.md`, `docs/baseline_analysis.md`, `experiment/results/motion_ablation/motion_tiny/report.md` |
| memory-bank-analysis | c347432, 0588cec, e2cce96 | `experiments/memory_bank_analysis/{scripts,utils,configs}`, `report.md` |
| oracle-memsel | f11e243 | `utils/oracle_selection.py`, `configs/oracle_full.yaml`, `results/oracle_full/metrics/oracle_summary.md` |
| samurai-threshold-sweep | e50831a | `configs/threshold_sweep_full.yaml`, `results/threshold_sweep_full/metrics/sweep_summary.md` |
| objectscoresweep | d429eb9 | `scripts/feature_signal_analysis.py`, `configs/objscore_sweep_full.yaml`, `results/feature_signal/summary.md`, `results/objscore_sweep_full/metrics/objgate_summary.md` |
| gated-memsel | c6113c8 | `utils/gated_selection.py`, `configs/gated_memsel_{,pr_}full.yaml`, `results/gated_memsel_{,pr_}full/metrics/*.md` |
| mask-oracle | e2da5ff (+ 문서 커밋) | `utils/mask_choice.py`, `utils/mask_ranker.py`, `scripts/{train_mask_ranker,mask_choice_analysis,verify_mask_choice}.py`, `configs/mask_*.yaml`, `scripts/report_*.py`, `results/mask_oracle_full/`, `results/mask_ranker_{train,train_app,eval}/`, `results/report_cache/`, `docs/final/` |

(VOS 브랜치의 경로는 모두 `experiments/memory_bank_analysis/` 아래입니다.)

## 부록 B. 실험 규모

| 실험 | 규모 |
|---|---|
| LaSOT 모션 ablation | 5개 모델 × 280개 시퀀스 |
| 메모리 분석 | 4개 모델 × 180개 비디오, 모델당 128만 개 질의-메모리 쌍 |
| 메모리 Oracle | 11개 변형 × 180개 비디오 |
| 임계값 sweep | 2340 run |
| object score 게이트 | 1440 run |
| gate 1차 / 2차 | 2160 / 1260 run |
| 마스크 Oracle + α sweep | 1620 run |
| 랭커 학습 데이터 | 1440 + 720 run (평가셋과 겹치지 않는 360개 비디오) |
| 랭커 평가 | 360 run |

## 부록 C. 용어

| 용어 | 뜻 |
|---|---|
| J&F | 영역 정확도 J(IoU)와 경계 정확도 F의 평균. VOS 표준 지표 |
| AUC (LaSOT) | IoU 문턱 21개에 대한 성공률 곡선 아래 면적. SOT 표준 지표 |
| Oracle | GT를 보고 고르는 상한 실험. 실전에서는 쓸 수 없음 |
| 메모리 오염 | 사용된 메모리 중 GT IoU가 낮은 프레임의 비율 |
| 달라붙는 오염 | 확신하며 틀린 메모리가 필터를 통과해 오래 남는 현상 |
| q-1 | 현재 질의 프레임의 바로 이전 프레임 |
| backfill | 버린 메모리 자리를 더 오래된 프레임으로 채우는 동작 |
| predicted IoU | 디코더가 후보마다 스스로 예측한 IoU (mask affinity) |
| object score | 물체가 프레임에 있는지에 대한 logit |
| KF-IoU / KF score | KF가 예측한 박스와 후보 마스크 박스의 IoU |
| α | SAMURAI 마스크 선택에서 KF-IoU에 주는 가중치(기본 0.25) |
| objthr0 | object threshold를 −1에서 0으로 되돌린 SAMURAI |
| paired 차이 | 같은 비디오에서 두 모델의 차이를 구해 평균한 값 |
| regret | 최선 후보의 GT IoU − 고른 후보의 GT IoU |
| AUROC / precision | 순위 매기기 능력 / 양성이라고 한 것 중 실제 양성의 비율 |
| NIS | 정규화된 innovation 제곱. KF 관측이 예측에서 얼마나 벗어났는지 |
