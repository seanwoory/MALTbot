# Config freeze + final test 사전 등록 (2026-12-28 20:37 회전)

목적: 최종 test 1회 개방 전에 설정을 동결하고 판정 규칙을 사전 고정한다. 이 문서 이후 test 결과를 보고 설정을 바꾸는 것은 금지(프로토콜 §2.1·§3.7). 바꾸면 경위를 원고에 고지하고 주장을 강등한다.

## 동결 설정 (헤드라인 모델)
- Config 3종: `perf_mace_atomref_fold0_full.yaml`(seed 42), `..._seed43.yaml`, `..._seed44.yaml` (repo main, repo_check 사본으로 파라미터 확인).
- 공통: runner `mace_descriptor`, backbone `mace_mh1`, mace_model `mh-1`, mace_head `mp_pbe_refit_add`, head MLP hidden 256, head_epochs 200, head_lr 1e-3, weight_decay 1e-4, batch 256, early_stopping_patience 20, freeze_backbone true, alignment_mode `atomref`, alignment_ridge 1e-6, train_pool_size 101201, fixed_val_size 5000, split_seed 42, strict_failures true, max_nan_ratio 0.0.
- AtomRef 계수는 inner-train(101,201) 잔차로만 적합. val/test 잔차 적합 금지.
- 최종 예측: 3시드 앙상블(예측 평균). 단일 시드 수치도 함께 보고. 앙상블 채택 근거: val 0.014230, 단일 평균 0.014996±0.000207 대비 5.11% 개선(사전 기준 3% 충족).
- 재학습 금지 범위: val(5,000)을 train에 합쳐 재학습하지 않는다. 검증된 바로 그 설정(inner-train 101,201)으로만 test를 평가한다. 이유: val 포함 재학습은 미검증 새 설정이며 val 수치와의 대응이 깨진다.

## 실행 전 확인 (test 접촉 전)
1. 헤드 가중치가 repo 아티팩트에 없음(results.json/preds_val/split만 영속화)을 확인함. 따라서 동일 config·seed로 head를 재학습해야 하며, descriptor 캐시(ids 106,201, 로컬 zip/Kaggle Output)를 재사용한다.
2. 재학습 후 val 재현 게이트: 3시드 val MAE 평균이 0.014996의 ±2% 이내이고 앙상블 val MAE가 0.014230의 ±2% 이내일 때만 test 평가로 진행한다. 벗어나면 test를 열지 않고 원인(캐시·BLAS·버전)부터 진단한다. 이 게이트는 test 접촉 전에만 적용된다.
3. test descriptor 추출: fold0 test 26,551개 구조. 추출 실패/NaN이 있으면 strict로 중단하고 기록한다. 부분 test 평가 금지.
4. 실행 경로: Kaggle(seanwoory/notebookd5cb276469) 새 Version, GPU T4 x2·Internet On. Colab과 동시 실행 금지. 결과 zip(Output)에 results.json·preds_test·split·로그를 남긴다.

## 판정 규칙 (사전 고정)
- 보고 수치: test MAE(앙상블 + 시드별), bias, Pearson, 원소별 bias. val 수치와 나란히 프로토콜 병기.
- test MAE가 val 앙상블(0.014230) 대비 상대 20% 이상 나쁘면(>0.017076): 원인을 분석해 원고에 쓰고 주장을 강등한다(프로토콜 §3.7). 설정을 고쳐 다시 여는 것은 금지.
- 20% 이내면: 성능·증거 차원 재채점(전망 +4, 단 단일 fold 캡 65가 총점을 묶으므로 캡 해제 전에는 총점 상승이 제한됨을 명시).
- 어떤 경우에도 from-scratch 리더보드 순위 주장은 하지 않는다(leakage: val 조성 99.24% MPtrj 존재, 헤드라인 겹침 조건부).

## 순서 제약
- 공식 fold1 학습은 fold0 test와 겹치는 구조를 train에 포함하므로, fold0 최종 test 평가가 끝난 뒤에만 시작한다. 그 전 일반화 주장은 stage-A 교집합 재분할(6.01배)로 한정한다.
- ChemRxiv 제출은 2027년 1월, 품질 우선(2026-12-26 사용자 결정). test 개방 시점은 원고 본문 완성 후로 한다.

## 적대적 검토(프로토콜 §6) 잔여 갭 — 원고 완성 전 닫을 것
1. 선행연구 차이(Huang et al. 2025 등) 인용 정확성: 서지 정보 원문 확인 필요(현재 원고는 이름만 언급, 연도·제목 미검증).
2. MACE-MH-1/MPtrj/OMAT-24/Matbench/CHGNet 인용 서지 확인 필요.
3. val로 고른 설정 수 기록: 대조군·scaling 포함 시도 목록을 원고 Methods 또는 부록에 명시(선택 편향 질문 대응).
4. 실패 실행 기록: results/에 실패가 남아 있는지 확인하고 원고에 한 줄 명시.
5. AI 도구 사용 고지문, ORCID, 소속(개인 연구자) — 제출 패키지 단계에서 사용자 확인 필요.
