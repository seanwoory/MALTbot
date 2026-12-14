# Colab 실행 런북 — 성능이 주인공, 정렬은 메커니즘 (fold 0)

목표는 **매우 우수한 모델의 성능 수치**다. 에너지 기준 정렬(AtomRef)은
그 성능이 왜 나오는지 설명하는 메커니즘이지, 논문의 주인공이 아니다.
주장은 MAE 수치로 세우고, 정렬 ablation은 그 수치를 뒷받침한다.

**설정 선택은 고정 validation(5,000개) MAE로만 한다. test는 마지막 1회만
평가하고, 그 전까지는 캐시조차 만들지 않는다(`skip_test_eval`).**

## 데이터 경로 (matbench 패키지 없음)

Colab Python 3.13에서는 `pip install matbench`가 실패한다(matbench 0.6이
matminer==0.7.4를 고정하고, pip가 matbench 0.5로 되돌리며 옛
scikit-learn 소스 빌드에서 죽는다). 그래서 `scripts/matbench_data.py`가
matminer와 같은 공식 출처(ml.materialsproject.org)에서 데이터 파일을
직접 받고, matminer `dataset_metadata.json`의 SHA-256으로 검증한 뒤,
공식 fold 정의(KFold 5, shuffle, random_state=18012019, 파일 순서 기준)를
numpy로 재현한다. fold가 달라지면 리더보드 비교가 무효가 되므로,
해시 불일치나 항목 수 불일치는 hard error다. 근거와 세부 사항은
`scripts/matbench_data.py` 모듈 docstring과 `tests/test_matbench_data.py`에
고정해 두었다.

## 성능 도달 전망 (문헌 근거)

| 경로 | 도달 가능 MAE (eV/atom) | 근거 |
|---|---|---|
| CHGNet frozen + AtomRef, full data | 0.03–0.06 (추정) | CHGNet MPtrj energy MAE 30 meV/atom; Matbench Discovery Eform MAE 약 0.06 |
| CHGNet full fine-tune + AtomRef, full data | 0.025–0.04 (추정) | Huang et al. 2025: AtomRef 정렬 후 formation MAE 29.38 meV/atom (r2SCAN test) |
| MACE-MH-1 frozen descriptor + head | 약 0.017 (주장, 미검증) | Matbench 미merge PR 주장 0.0169 (2026-03) |
| ORB-V2 full fine-tune | 0.0094 (보고값, fold 0) | MatterTune Table 2 |
| JMP-S full fine-tune | 0.0136 (보고값, fold 0) | MatterTune Table 2 (원 JMP-S 결과) |
| 리더보드 Top-1 (coGN, 5-fold 평균) | 0.0170 | Matbench 공식 리더보드 |

결론: **CHGNet만으로는 Top-1 근접이 어렵다.** 연내 Colab 예산으로
Top-1(0.0170) 근접/돌파가 가능한 경로는 강한 백본(MACE-MH-1 descriptor
또는 ORB-V2/JMP-S fine-tune)으로의 교체이며, CHGNet 트랙은 그 비교
기준선이자 메커니즘(정렬) 검증용이다. 백본 선언은
`scripts/backbones.py`에 모아 두었고, 어댑터가 없는 백본을 config에서
고르면 조용히 CHGNet으로 대체하지 않고 명시적으로 실패한다.

주의: 사전학습 백본은 Matbench 구조와 사전학습 데이터가 겹칠 수 있어
리더보드(처음부터 학습한 모델)와 직접 순위 비교를 주장하지 않는다.
성능 수치는 fold 0 validation/test로 명시해 보고한다.

## 성능 레버 우선순위

1. **백본 교체** — 가장 큰 레버. CHGNet 하한 약 0.03 vs ORB-V2 보고
   0.0094. MACE-MH-1 descriptor 추출은 구조당 1회 forward라 Colab에서
   수 시간 수준으로 추정되며, 이후 head 학습은 싸다.
2. **데이터량** — 20k → full(101,202). frozen head는 캐시 재사용 시
   epoch 비용이 낮아 full 학습이 가능하다.
3. **학습 길이/조기종료** — frozen 30 epoch, patience 5. validation으로
   멈춘다.
4. **앙상블** — seed 3개 평균. `scripts/ensemble_preds.py`로 validation
   예측을 평균낸다. 보통 상대 수 % 개선.
5. **full fine-tune** — frozen보다 비싸고 이득이 불확실하다. CHGNet
   full-data 1회로 상한을 확인한 뒤 판단한다.

## 실행 순서 (노트북 셀 순서와 동일)

`notebooks/colab_alignment_fold0.ipynb`를 GPU 런타임으로 위에서 아래로
실행한다. `GH_TOKEN` push 없이 결과 zip만 내려받는다.

1. Clone(`main`) + 설치 + compileall/단위 테스트.
2. Smoke: `zeroshot_atomref_fold0_n100`, validation 200개로 축소.
3. **H1 게이트 (30분 이내)**: `zeroshot_none`, `zeroshot_atomref`
   N=10/100/1k, `shuffled_atomref` 음성 대조군. 학습 없이 AtomRef
   fit만으로 validation MAE가 어디까지 떨어지는지가 메커니즘 증거다.
   판정: N=1k에서 ≤0.10 강한 성공, ≤0.20 성공.
4. **성능 본선**: `perf_chgnet_atomref_full` (full data, frozen, 30
   epoch). 이어서 seed 43/44 앙상블 멤버와
   `perf_chgnet_atomref_fullft_full`.
5. **H2 scaling**: 정렬 4종 × N=100/1k/5k/20k + N=1k seed 반복.
   모든 N이 같은 validation 5,000개를 공유하고 train subset은 nested다.
6. **H3 대조군**: `fullft_none` vs `fullft_atomref`, N=1k/5k 쌍둥이
   config (lr·epoch·step 동일).
7. 요약: `scripts/analyze_scaling.py` (데이터 등가량은 측정 구간 내
   하한으로만 보고) + `scripts/ensemble_preds.py`, 결과 zip 다운로드.

백본 교체 config(`perf_mace_mh1_descriptor_full`,
`perf_orb_v2_fullft_full`)는 어댑터 구현 전까지 `enabled: false`다.
어댑터가 붙으면 같은 순서의 성능 본선 자리에 넣는다.

## 프로토콜 원칙

- `train_pool_size`는 inner train의 정확한 크기다. validation은
  `fixed_val_size=5000`으로 고정되며 어떤 N에서도 같은 구조다.
- 정렬 fit은 inner train 잔차에만 한다. validation/test로 fit하지 않는다.
- `strict_failures=true`: 실패 batch·skip·NaN이 있으면 중단한다.
- `record_mode=never`: fold 0 결과는 Matbench에 record하지 않는다.
- 캐시는 Colab 로컬 SSD(`cache_location=local`). 런타임이 끊기면
  캐시도 사라지므로, 비싼 구간(full data, N=20k)은 한 런타임에서
  연속 실행한다.
- 지표: validation MAE가 주 지표. bias, 원소별 bias, Pearson, 잔차의
  조성 의존성 R², dummy(평균 예측) MAE, 학습 파라미터 수, 벽시계
  시간을 `results.json`의 `fold_diagnostics`에 함께 기록한다.

## 결과 파일에서 확인할 것

각 실험 폴더 `results/daily/<DATE>/reference_frame/<exp>/`에:

- `results.json`: `effective_config`(backbone 포함), `protocol`,
  `fold_diagnostics`(alignment 계수, val_metrics, 실패 batch 수), `versions`.
- `split_fold_0.json`: 선택 인덱스와 고정 validation 인덱스,
  `test_evaluated=false` 확인.
- `history_fold_0.csv`: epoch별 validation MAE.
- `preds_val_fold_0.csv`: validation 예측 (앙상블 입력).

실행이 끝나면 zip을 그대로 전달한다. 숫자를 골라 적지 않는다.
