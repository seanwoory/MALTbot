# A안 Colab 실행 런북 — AtomRef/offset 정렬 ablation (fold 0)

목표: CHGNet을 formation energy(`matbench_mp_e_form`)로 전이할 때 에너지 기준
정렬 방식이 데이터 효율을 어떻게 바꾸는지 fold 0에서 검증한다.
**설정 선택은 inner validation MAE로만 한다. test MAE를 보고 설정을 바꾸지 않는다.**

## 원칙

- `GH_TOKEN` push 없음. 결과 파일만 zip으로 내려받는다.
- `data_fraction`은 fold train pool에서 한 번만 적용된다.
  `data_fraction=0.05` ≈ train pool 106k 중 약 5.3k 선택, 그중 90%가 inner
  train(약 4.8k), 10%가 inner validation이다.
- `test_fraction=1.0` 고정: test는 전체 fold를 평가한다.
  `record_mode=never`: fold 0 ablation은 Matbench에 record하지 않는다.
- `strict_failures=true`: 실패 batch·skip·NaN이 있으면 실행이 중단된다.
  조용히 빠진 데이터로 만든 숫자는 쓰지 않는다.
- 캐시는 Colab 로컬 SSD(`cache_location=local`)를 쓴다. Drive 캐시는 느리다.

## 실행 방법 (권장: 전용 노트북)

`notebooks/colab_alignment_fold0.ipynb`를 Colab에서 열고 GPU 런타임으로
위에서 아래로 실행한다. 노트북이 하는 일:

1. 이 브랜치(`fix/p0-alignment-pipeline`)를 clone한다.
2. `chgnet`, `matbench`, `pymatgen`, `pyyaml`을 설치하고 버전을 출력한다.
3. smoke 1회: `align_atomref_fold0_5k`를
   `MALTBOT_DATA_FRACTION=0.001 MALTBOT_TEST_FRACTION=0.01 MALTBOT_EPOCHS=1`로
   실행해 import·캐시·학습·결과 파일 생성을 확인한다.
4. 본실험 4종을 순서대로 실행한다.
5. `results/`와 `RESULTS.md`를 zip으로 묶어 다운로드한다.

수동으로 실행하려면:

```bash
git clone -b fix/p0-alignment-pipeline https://github.com/seanwoory/MALTbot.git
cd MALTbot
pip install -q chgnet matbench pymatgen pyyaml
python -m compileall -q scripts tests
python tests/test_energy_alignment.py

export MALTBOT_BATCH_RUN_NAME=align_fold0_5k
export MALTBOT_DATE=$(TZ=Asia/Seoul date +%F)
for exp in align_none_fold0_5k align_scalar_fold0_5k align_atomref_fold0_5k align_composition_head_fold0_5k; do
  python -u scripts/run_experiment.py --exp-name "$exp"
done
```

환경변수로 덮어쓸 수 있는 값: `MALTBOT_DATA_FRACTION`,
`MALTBOT_TEST_FRACTION`, `MALTBOT_EPOCHS`, `MALTBOT_BATCH_SIZE`,
`MALTBOT_CACHE_ROOT`, `MALTBOT_CACHE_LOCATION`, `MALTBOT_DATE`,
`MALTBOT_BATCH_RUN_NAME`.

## 첫 실험 세트 (fold 0, ~5k train pool)

| 실험 | alignment | backbone | 목적 |
|---|---|---|---|
| `align_none_fold0_5k` | none | frozen head | 정렬 없음 baseline |
| `align_scalar_fold0_5k` | scalar offset | frozen head | 상수 offset만으로 충분한가 |
| `align_atomref_fold0_5k` | 원소별 AtomRef | frozen head | A안 본선 |
| `align_composition_head_fold0_5k` | 없음(head 흡수) | frozen head | 기존 0.467 방식 재현 |
| `align_atomref_fullft_fold0_5k` | AtomRef | full, lr 1e-5 | 제한적 full fine-tune (위 결과 확인 후) |

공통: epochs 10(head) / 5(full), batch 32, lr 1e-3(head), seed 42,
split_seed 42, val_ratio 0.1, strict_failures, record_mode=never.

판정 기준 (validation MAE 기준):

- 정렬 방식 간 차이가 일관되면 가장 좋은 정렬로 데이터 scaling
  (1k=`data_fraction 0.01`, 20k=`0.2`, full=`1.0`)을 진행한다.
- fold 0 validation MAE 0.10 이하: 다음 단계(full fold head) 진행.
- 0.10 초과: full fine-tune을 늘리지 말고 정렬 ablation 중심 note로 축소한다.

## 결과 파일에서 확인할 것

각 실험 폴더 `results/daily/<DATE>/align_fold0_5k/<exp>/`에:

- `results.json`: `effective_config`, `protocol`, `fold_diagnostics`
  (alignment 계수, fit 전후 residual MAE, best_val_mae, 실패 batch 수),
  `versions` 포함.
- `effective_config.json`: 실제 적용된 설정 단일 진실.
- `split_fold_0.json`: 선택된 train/test 인덱스, inner split 위치.
  `test_used_for_selection=false` 확인.
- `history_fold_0.csv`: epoch별 val MAE·NaN·실패 batch.
- `preds_fold_0.csv`: test 예측 전체.

실행이 끝나면 zip 파일을 그대로 전달한다. 숫자를 골라 적지 않는다.

## 주의

- 첫 실행은 그래프 캐시 빌드 때문에 오래 걸릴 수 있다. 같은 런타임에서
  4종을 연속 실행하면 캐시를 재사용한다. 런타임이 끊기면 캐시도 사라진다.
- CHGNet 사전학습 데이터(MPtrj)와 Matbench 구조 중복 가능성은 논문에
  명시해야 한다. 리더보드 순위 주장은 하지 않는다.
- test 결과를 본 뒤 설정을 바꾸면 그 test는 더 이상 깨끗한 평가가 아니다.
  설정 변경은 validation 근거로만 한다.
