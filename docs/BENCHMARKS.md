# GIFT-Eval, TIME, fev-bench 평가

`python -m pfn_ts.benchmarks`는 기존 fresh synthetic 체크포인트를 로드해
세 벤치마크의 공식 데이터와 예측 시점에서 평가한다. GIFT-Eval은 공식
GluonTS 평가기, TIME은 공식 metrics/saver, fev-bench는 공식 `fev` task와
point metric 평가기를 사용한다. 각 `protocol.json`에는 체크포인트 및
범위와 지표 제한이 기록된다. 별도로 학습하지 않는다.

## 환경

프로젝트 루트에서 Python 3.12와 모델 실행에 필요한 PyTorch/LimiX가 설치된
기존 환경을 이용해 별도 venv를 만든다. 기존 환경과 체크포인트는 수정하지 않는다.

```bash
cd /path/to/pfn_ts_lab
python -m venv --system-site-packages .venv-bench
.venv-bench/bin/python -m pip install -e '.[benchmarks]'
.venv-bench/bin/python -m pip install --no-deps 'gluonts==0.15.1'
.venv-bench/bin/python -m pip install --no-deps \
  'salesforce-gift-eval @ git+https://github.com/SalesforceAIResearch/gift-eval.git@40124b11a577684c4dc9293cc00dbd5265d9d0a1' \
  'timebench @ git+https://github.com/zqiao11/TIME.git@8a7dd6927b5c9e661f4bb9923b0275975301922a'
```

GIFT-Eval과 TIME upstream 패키지 및 GluonTS가 NumPy 1.x를 요구하는 반면
이 프로젝트는 NumPy 2.x를 요구한다. 위 설치는 평가에 필요한 코드만
`--no-deps`로 설치하므로 공식 패키지의 전체 의존성이 충족된 환경은 아니며
`pip check`가 실패한다. 이 저장소의 실측 결과는 NumPy 2.5.5,
GluonTS 0.15.1, datasets 2.21.0에서 실행했다. 다른 데이터나 버전의
호환성까지 검증한 것은 아니다. `--system-site-packages` 환경은 기반 환경의
패키지에 의존하므로 환경 변경 시 결과를 재검증해야 한다.

## 실행

아래 `best.pt`는 synthetic validation으로 선택된 체크포인트의 예시다.
체크포인트와 별도로 설정에 기록된 LimiX manifest, 원본 코드 및 가중치도
준비해야 한다. config의 상대 경로는 실행 디렉터리를 기준으로 한다. 기존 ETT
실험이 아키텍처 선택에 영향을 주었고, LimiX 사전학습 데이터와 평가 데이터의
중복은 독립적으로 검증하지 않았다. 이는 결과의 zero-shot 해석에 필요하다.
다른 fresh synthetic 체크포인트는 `--checkpoint`로 지정한다.

```bash
CHECKPOINT=/path/to/trained/best.pt
PY=.venv-bench/bin/python
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# GIFT 공식 M4 weekly 태스크 전체 359개 예측
$PY -m pfn_ts.benchmarks gift --checkpoint "$CHECKPOINT" --device cuda:0 \
  --context-length 96 --dataset m4_weekly --term short --download \
  --output-dir artifacts/my_gift_m4_weekly

# TIME 공식 Global Influenza 태스크 전체
$PY -m pfn_ts.benchmarks time --checkpoint "$CHECKPOINT" --device cuda:0 \
  --context-length 96 --dataset Global_Influenza/W --term short --download \
  --output-dir artifacts/my_time_influenza

# fev-bench 공식 epf_np의 모든 window
$PY -m pfn_ts.benchmarks fev --checkpoint "$CHECKPOINT" --device cuda:0 \
  --context-length 96 --dataset epf_np --output-dir artifacts/my_fev_epf
```

`--dataset`과 `--term`은 반복 지정할 수 있다. 전체 태스크는 `--dataset`을
빼고 `--full`을 지정한다. 전체 데이터 다운로드와 GPU 계산에는 상당한 시간과
저장 공간이 필요하다. `--max-items N`(GIFT/TIME) 또는 `--max-windows N`(fev)은
공식 예측 시점을 유지한 앞부분 smoke 평가이며, 전체 태스크 점수가 아니다.
기존 output을 덮어쓰지 않으므로 매 실행마다 새 디렉터리를 사용한다.
GIFT/TIME 데이터는 `--dataset-root`로 재사용할 수 있으며, `--download`를
사용할 때 데이터 revision을 고정한다. 로컬 사본만 사용하면 revision은
검증되지 않은 것으로 기록된다. fev는 Hugging Face 데이터의 현재 revision을
로드하며, task YAML의 소스 commit과 SHA256은 고정한다.

공통 예측기는 최근 `--context-length`개 관측값을 사용하고 입력의 평균과 표준편차로
정규화한다. 시간 좌표는 실제 시간 간격을 시간 단위로 사용한다. 관측 구간의
결측치는 관측 구간 내 forward-fill 및 앞부분 backfill로 처리하고, 전체가
결측인 채널과 무한대는 기본적으로 거부한다. 이전 전체 벤치마크의 결측 처리에
맞추려면 `--all-missing zero`로 전체 관측 구간이 결측인 채널을 0으로 채울 수 있다.
미래 정답은 모델 입력으로 사용하지 않는다.
체크포인트가 시간 단위 synthetic 데이터로 학습되었기 때문에 서로 다른 주기의
평가 결과는 그 외삽 조건을 포함해 해석해야 한다.
체크포인트에 저장된 `continuous_calendar14` 또는 `running_calendar` 모드는
원본 시계열의 시작 시각 및 빈도 또는 명시적 시간 배열을 사용해 calendar 특성을
만든다. 실제 시각이 없으면 calendar 모드 실행을 거부한다. 각 결과에는 코드의
git revision, `src/pfn_ts` Python 파일 전체의 SHA-256, 시간 특성 모드와 실제
채널 상호작용 모듈 사용 여부가 기록된다. 코드 해시는 git에 커밋되지 않은 평가
어댑터까지 포함한다.

GIFT/TIME 공식 평가기는 분위수 입력을 요구하므로 모든 분위수에 점 예측을
복제한다. 따라서 MASE/MSE/MAE 같은 점 예측 지표는 확인할 수 있지만 CRPS,
quantile loss, MSIS 등은 **보정된 확률 예측의 성능이 아니다**. fev-bench는
공식 SQL 및 분위수 대신 `fev`의 MASE와 WAPE를 계산하며, 공변량을 사용하지
않는다. 이 point-metric CLI는 전체 task와 window를 평가했을 때
`complete_task_coverage: true`를 기록한다. 공식 확률 평가 제출이 아니므로
`complete_benchmark`와 `leaderboard_submission_ready`는 false로 남는다.
이전 비교 실험의 fev SQL은 `fev_dirac` 경로에서 점 예측을 모든 분위수에
복제해 계산한 값이다. 이는 점 예측으로 만든 퇴화 분포의 SQL이지 보정된
확률 예측 점수가 아니다. 어느 경우에도 이 결과를 세 벤치마크 전체 리더보드 점수로 취급하지
않는다. GIFT는 공식 관례에 따라 다변량을 단변량 항목으로 확장하며 TIME과
fev는 각 task의 target 채널을 모델에 함께 전달한다.

## 여러 모델 비교

`scripts/benchmark_full.py`로 생성한 같은 벤치마크의 `progress.json`을 사용해,
모든 모델에서 완료한 동일 task의 MASE를 비교할 수 있다.

```bash
python scripts/compare_benchmark_runs.py \
  --run pfn_ts=artifacts/pfn_ts/gift/progress.json \
  --run baseline=artifacts/baseline/gift/progress.json \
  --output-dir artifacts/gift_comparison
```

`summary.json`에는 공통 task의 raw MASE 산술평균과, 모든 값이 양수인 경우
기하평균이 기록된다. `task_mase.csv`에는 task별 값이 나온다. 모든 task는
동일한 가중치를 갖는다. fev에서 같은 `dataset_config`에 여러 task가 있으면
각각 별개의 task로 동일하게 한 번씩 집계한다. MASE 자체는 학습 구간의
seasonal-naive 오차로 스케일링되지만, 여기서 제공하는 기하평균은 별도
seasonal-naive 예측의 MASE로 다시 나눈 비율이나 공식 리더보드 점수가 아니다.
누락되거나 유효하지 않은 점수는 모든 모델의 집계에서 함께 제외하며, 서로 다른
예측 길이·window 등 task 설정은 거부한다. 기본 데이터 일치 검사는 로컬 파일의
경로·크기·수정시각에만 기초하므로 내용과 upstream revision까지 증명하지 못한다.
과거 실행처럼 해당 기록이 없거나 서로 다른 로컬 사본을 사용하는 경우, 직접 데이터
출처를 확인한 후에만 `--allow-unverified-data`를 추가한다. 불완전한 결과의 공통
부분집합 점수는 전체 벤치마크 점수가 아니다. `--trust-legacy-resume`으로 복원한
공통 task도 과거 실행의 identity를 검증할 수 없으므로 기본 비교에서 거부하며,
명시적으로 허용하면 요약의 `legacy_unverified_common_tasks`에 표시한다.

공식 출처: [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval),
[TIME](https://github.com/zqiao11/TIME), [fev-bench](https://github.com/autogluon/fev).
