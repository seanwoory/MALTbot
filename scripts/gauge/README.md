# 사전등록 A 러너 (게이지 투영 FT) — 스테이징

사전등록 `../prereg_A_gauge_projection.md`의 small-N 판정 실행 패키지.
수학·고정값은 MATH.md, 오프셋 스캔 설계는 OFFSET_SCAN_MEMO.md.

## 파일

- `gauge_math.py` — 수학 코어 (NumPy만): arm 정의, 동결 config, 투영 기저,
  대리 손실 기울기, 오염 비율, 섭동 인터페이스, 가드.
- `run_gauge_ft.py` — torch 러너. repo `scripts/`의 H3 파이프라인
  (그래프 캐시, predict, 정렬 fit, nested split) 재사용.
- `test_gauge_math.py` — 단위 테스트 18개 (로컬 통과 확인, 2026-12-30).
- `analyze_results.py` — preds 아티팩트 재계산 + 킬 스위치 KS1/KS2/KS4 판정.
- `frozen_config.json` — 동결 config 스냅샷 (gauge_math.FROZEN_CONFIG와 동일).
- `MATH.md`, `OFFSET_SCAN_MEMO.md`, 이 파일.

## 실행 순서 (다음 회전)

1. 이 디렉터리를 repo에 반영 (브랜치 1개·push 1회·PR 1개·머지 1회로 묶기).
   위치 제안: `scripts/gauge/` 또는 `experiments/gauge_A/`. 러너는
   `--scripts-dir`로 repo scripts를 가리키므로 위치 무관.
2. Kaggle 스모크: gauge arm 1개 run만 먼저 (아래 셀의 SMOKE 줄).
   확인 항목: epoch 로그, val MAE가 0.03대인지, contamination.csv의
   ratio가 0~1인지, results.json status=completed, test_evaluated=false.
   로컬에 torch가 없어 러너 자체는 여기서 처음 실행된다 — 스모크 없이
   그리드 전체를 돌리지 않는다.
3. 본 그리드 30 runs (resume 지원: 완료 run은 자동 skip, 세션 끊겨도
   같은 셀 재실행으로 이어짐). 순서: N=5,000 블록(시드 42→44, arm 5종)
   먼저, 그다음 N=1,000. 중단돼도 N=5,000 판정부터 성립한다.
4. 결과 회수 후 `python3 analyze_results.py <results_root>`로 아티팩트
   재계산·킬 스위치 판정. 로그 수치는 인용하지 않는다.
5. 판정 결과와 무관하게 같은 날 loop_state 기록·재채점 (반증 시 감점).

## Kaggle 셀 (복사해 실행)

전제: Kaggle 노트북 GPU T4 x2 + Internet on (seanwoory 계정, 전화 인증 완료).
repo가 공개이거나 토큰이 준비된 경우 기준. A_gauge 파일이 repo에 반영된 뒤
경로만 맞추면 된다. 반영 전이면 이 디렉터리를 노트북에 업로드해
`/kaggle/working/A_gauge`에 두고 REPO만 clone해도 된다.

```python
import os, subprocess, sys
os.chdir("/kaggle/working")
if not os.path.exists("MALTbot"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/seanwoory/MALTbot.git"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "chgnet==0.3.0", "pymatgen"], check=True)

GAUGE = "/kaggle/working/MALTbot/scripts/gauge"   # 실제 반영 경로로 수정
COMMON = ["--scripts-dir", "/kaggle/working/MALTbot/scripts",
          "--out-dir", "/kaggle/working/gauge_A_results",
          "--cache-root", "/kaggle/working/maltbot_cache"]

# SMOKE (먼저 이것만): gauge N=1000 seed42 1 run, 약 3-4분 + 캐시 빌드
subprocess.run([sys.executable, f"{GAUGE}/run_gauge_ft.py", *COMMON,
                "--arms", "gauge_ft", "--ns", "1000", "--seeds", "42"],
               check=True)

# 본 그리드 30 runs (resume 가능). 스모크 run은 완료로 skip된다.
subprocess.run([sys.executable, f"{GAUGE}/run_gauge_ft.py", *COMMON],
               check=True)
subprocess.run([sys.executable, f"{GAUGE}/analyze_results.py",
                "/kaggle/working/gauge_A_results"], check=True)
```

주의: Colab과 동시 실행 금지. 데이터(matbench_mp_e_form)는
`matbench_data.py`가 공식 URL에서 해시 검증 후 자동 다운로드한다.

## 예상 실행 시간 (H3 실측 근거)

H3 Kaggle 실측 (2026-12-28): N=5,000 epoch당 ~55초 (train 157배치 +
val 5,000 예측), 5 epoch ≈ 4.6분. 정렬 fit 예측·최종 val·train 진단
예측 각 ~15-20초 추가.

- N=5,000 run: ~5.5-6분 × 15 runs ≈ 85-90분
- N=1,000 run: epoch당 train 32배치 + val 5,000 예측이 지배적이라
  ~30초/epoch 추정, run당 ~3분 × 15 ≈ 45분
- 그래프 캐시 빌드 1회: 10,000 구조 (H3 세션에서 4,000개 신규 빌드
  포함 전체가 수 분 단위였음; 보수적으로 10-20분)
- 합계: 약 2.5-3시간, 단일 GPU 세션. T4 x2여도 러너는 GPU 1개만 사용.
  세션이 끊기면 resume으로 이어받는다.

## 남은 위험

1. **CHGNet 에너지 출력 연결 지점**: 학습은 `model(bg, task="e")["e"]`,
   정렬 fit·val 평가는 `predict_graph` 경로다 (H3와 동일하게 유지).
   두 경로의 eV/atom 스케일이 어긋나면 a0와 학습 잔차가 어긋난다.
   H3에서 val MAE 0.0315가 나왔으므로 스케일 일치는 간접 확인됐으나,
   스모크에서 epoch 1 huber 손실이 정렬 arm 기준 ~0.0013대인지
   (H3 실측 0.001274) 반드시 대조할 것. 크게 다르면 중단하고 원인 확인.
2. **조성 행렬 연결**: C는 구조의 원자 분율에서 만들고 배치 인덱스와
   함께 이동한다 (H3의 chunk-aware shuffle이 조성 대응을 깨는 문제를
   피하려고 순열을 인덱스 단위로 적용). val 미등장 원소는 보정에서
   제외되며 행 합 < 1이 된다 (H3와 동일). train 원소 집합 크기는
   results.json split.elements에 기록된다.
3. **s_table staleness**: 투영이 rolling 테이블 기반 근사다 (MATH.md §4).
   종료 시 staleness 지표가 기록되며, 값이 크면(예: >0.3) 해석에
   명시해야 한다.
4. **a 학습률 1e-3**: 실행 전 고정값이며 사후 조정 금지. a가 과하게
   흔들리면 gauge/random/scalar 전부에 같은 규칙이 적용되므로 arm 간
   비교는 유지되지만, frozen 대비 KS1 해석에는 a 추적 효과가 섞인다
   (MATH.md §7).
5. **러너 미검증 구간**: torch 경로(콜레이트, 체크포인트 복원, 캐시)는
   로컬에서 실행 못 했다. 스모크 1 run이 게이트다.
6. **KS1 여유 공간**: frozen 대비 10% 개선은 H3 수치 기준 ≤0.0284로
   요구 수준이 높다 (MATH.md §7). 실패도 사전등록된 결과로 기록한다.
