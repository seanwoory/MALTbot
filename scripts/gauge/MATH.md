# 게이지 투영 파인튜닝 수학 정의 (사전등록 A, 실행 전 고정)

사전등록: `../prereg_A_gauge_projection.md`. 이 문서는 실행 전에 고정하는
구현 수학이며, 실행 후 기준 변경 시 이유·날짜를 남기고 기존 판정을 병기한다.

## 1. 표기

학습 집합 N개 구조, 에너지 단위 eV/atom.

- `E_i`: 백본(CHGNet) 에너지 출력. 학습 시 `model(bg, task="e")["e"]`,
  평가·정렬 fit 시 기존 H3와 동일하게 `predict_graph` 경로.
- `C`: N×n_el 원자 분율 행렬. 원소 집합은 inner-train에서만 결정
  (val의 미등장 원소는 보정에서 무시 — H3 `AlignmentModel.correction`과 동일).
  train 행 합 = 1.
- `a`: AtomRef 벡터. `y`: formation energy 타깃.
- 잔차(예측−타깃) `r = E + C a − y`. 부모 지시의 `r = y − E − C·a`와 부호만 반대.
- Huber 기울기 `s_i = clamp(r_i, −δ, δ)`, δ=1 (H3 `nn.HuberLoss()` 기본값).
  `s/B`가 배치 평균 Huber 손실의 `E`에 대한 기울기다.
- 투영 부분공간 기저 `Q` (N×k, 직교정규), `P = Q Qᵀ`.

## 2. 대조군 5종 = (a 초기화, a 학습 여부, Q)만 다름

| arm | a_init | a 학습 | Q |
|---|---|---|---|
| (1) none_ft | 0 | 동결 | 없음 (P=0) |
| (2) atomref_frozen_ft | a0 (ridge fit) | 동결 | 없음 — Huang 절차, H3 쌍둥이 |
| (3) gauge_ft | a0 | 학습 | col(C)의 기저, k=rank(C) |
| (4) random_ft | a0 | 학습 | 무작위 직교 k차원, k=rank(C) |
| (5) scalar_ft | a0 | 학습 | 상수 방향 1/√N·1, k=1 |

a0는 H3와 동일하게 inner-train 잔차 `y − E_pretrained`에 ridge 1e-6으로
fit한다. 정렬 arm 전부가 같은 a0에서 출발하므로 arm 간 차이는 투영 방향과
a 학습 여부뿐이다. (a를 0에서 학습시키는 변형은 오프셋 스캔 단계에서
섭동 규모로 연속적으로 다룬다 — OFFSET_SCAN_MEMO.md.)

## 3. 왜 배치 단위 투영이 아닌가 (퇴화)

사전등록의 "매 스텝 잔차 분해"를 배치 B=32 안에서 문자 그대로 구현하면
`P = Q Qᵀ`, Q = col(C_batch) 기저인데, C_batch는 32×~84이고 행이 희소해도
rank가 거의 항상 32다. 현실적 원소 빈도 시뮬레이션(2026-12-30, 300개 배치):
rank 평균 31.99, P(rank=32)=0.99, 배치당 등장 원소 평균 48개.
rank=32이면 P=I라 백본 기울기가 항등적으로 0이 되어 gauge arm은
"백본 동결 + a만 학습"으로 퇴화하고, 킬 스위치 1 판정이 메커니즘이 아닌
배치 크기 인공물이 된다.

게이지 자유도는 데이터셋 함수공간의 성질이지 배치의 성질이 아니다.
full-batch 기울기에서 정확한 게이지 투영은 학습 집합 전체 R^N 위의
col(C) 투영이다. 본 구현은 그 full-batch 투영을 미니배치 스텝 수·lr을
바꾸지 않고 실행한다 (§4). 배치 단위 투영은
`--projection-scope batch`로 남겨 두었으나 ablation 전용이며 기본값이 아니다.

## 4. 구현: stop-gradient 대리 손실 + rolling s 테이블

배치 S (크기 B)에 대해, `g = (P s_table)_S`를 상수(stop-gradient)로 두고

```
L = mean_i huber(r_i) − (1/B) Σ_{i∈S} sg[g_i] · E_i
```

그러면 정확히

- `∂L/∂E_S = (s_S − g)/B` — 백본은 투영된 기울기로만 학습
- `∂L/∂a = C_Sᵀ s_S / B` — AtomRef는 조성 기울기 전체를 받음 (Q와 무관)

`s_table ∈ R^N`은 샘플별 Huber 기울기의 rolling 테이블이다. 초기화는
정렬 fit용 초기 예측에서, 이후 샘플이 배치에 들어올 때마다 현재 s로
갱신한다(나이 ≤ 1 epoch, 배치 내 샘플은 현재 값). s_table이 현재
full-train s와 같으면 백본 기울기는 full-batch 게이지 투영 기울기의
배치 슬라이스와 정확히 같다. 순수 조성 잔차 `s = Cδ`이면 gauge arm의
백본 기울기는 0이다 (단위 테스트로 고정).

근사 오차는 s_table의 staleness뿐이다. epoch당 val MAE 변화가 ~5e-4인
정렬 arm에서는 s 드리프트가 작고, 러너가 종료 시
`||P(s_table − s_final)|| / ||P s_final||`와 s 나이 통계를 기록해
사후에 크기를 확인할 수 있게 했다. none arm에서는 s가 포화(±1)돼
드리프트 자체가 작다.

동등성 검증: `gauge_math.surrogate_loss_and_grads`가 위 식의 NumPy
기준 구현이며, 유한차분·직교성·누출 없음·a 갱신 방향을
`test_gauge_math.py` 18개 테스트로 고정했다. torch 러너는 같은 식을
한 줄씩 미러링한다 (로컬에 torch가 없어 러너 자체는 Kaggle 스모크로 검증).

## 5. 고정 하이퍼파라미터 (실행 전 확정, 사후 조정 금지)

H3 실측 EFFECTIVE_CONFIG (Kaggle 2026-12-28) 그대로:
epochs 5, batch 32, lr 1e-5, weight decay 1e-4, AdamW betas (0.9, 0.999)
eps 1e-8, Huber δ=1, early stopping patience 2 (best val epoch 복원,
백본+a 함께), split_seed 42, 고정 val 5,000, nested train N=1,000/5,000,
정렬 ridge 1e-6, 시드 42/43/44, fold 0, test 미접촉.

신규 고정값 (AtomRef):
- 초기화 a0 (위 §2). 학습률 1e-3, weight decay 0, 백본과 별도 AdamW 그룹.
  근거: a는 선형 헤드라 5 epoch 안에 백본 드리프트를 따라가야 한다.
  Adam 스텝 크기 ≈ lr이므로 최대 이동량은 N=1,000에서 ~0.16,
  N=5,000에서 ~0.79 eV/atom (기울기 부호 일관 시). weight decay는
  기준 에너지를 0으로 끌어당길 물리적 근거가 없어 0.
- random 투영 시드 = run_seed×1000003+17 (시드마다 다른 부분공간).
- 배치 순서: RandomState(seed) 순열, epoch마다 동일, arm 간 동일.
  H3의 chunk-aware 순서와는 다르다 (캐시 청크 10개 < LRU 30이라 불필요;
  세션 간 재현성과 arm 간 동일성이 우선). 순서 해시를 results에 기록.
- arm (2)의 잔차 계산은 타깃 이동(H3) 대신 예측 이동 `E + C a`로 계산한다.
  수학적으로 동일, 부동소수점 차이만 존재. 비교 기준은 이 러너 안의
  arm (2)이며 H3 수치 0.031501은 참조값이다.

## 6. 기록 지표

- 기울기 오염 비율 `||P_C s_table|| / ||s_table||` (전역)와 배치 슬라이스
  비율을 매 배치 기록 (contamination.csv). 전 arm에서 gauge 기저로 계산해
  none arm의 붕괴 과정과 정렬 arm의 드리프트를 같은 자로 본다.
  사전등록 정의 "조성 성분 기울기 norm / 전체 기울기 norm"과 일치
  (기울기 = s/B, B 약분).
- 시드별 val MAE·bias·Pearson·원소별 bias·잔차 조성 R², val preds csv
  (position, fold_train_index, y_true, y_pred, 백본 성분, 보정 성분),
  results.json (status, config 전체, test_evaluated=false, a_init/a_best,
  rank 통계, staleness, wall time). 확정 수치는 preds 아티팩트 재계산으로만.

## 7. 해석 경계 (사전등록 킬 스위치와 연결)

- KS1: gauge가 frozen 대비 N=5,000에서 상대 10% 이상 + paired 차이 >
  paired std 2배. "시드 std"의 operative 해석은 paired 차이 std로
  실행 전에 고정한다 (analyze_results.py). arm별 std도 함께 출력.
- gauge 우위가 a 추적(joint training) 때문일 가능성은 random/scalar
  arm이 같은 a 학습 규칙을 쓰므로 KS2/KS4로 분리된다. 단, "투영 없는
  joint training" arm은 사전등록 5종에 없어 직접 대조는 없다.
  필요하면 사전등록 개정으로 추가한다 (인터페이스는 projection=none +
  a 학습 조합을 이미 지원).
- frozen arm의 여유 공간 주의: H3에서 frozen FT는 epoch 1→5에
  0.0328→0.0315로만 개선됐고 정렬 fit 잔차 자체가 0.0319였다.
  KS1의 10% 개선(≤0.0284)은 상당한 요구이며, 실패 시 동등성 기록이
  사전등록된 결과다. 기준을 움직이지 않는다.
