# Continuous calendar14 time features

새 실험의 기본 모드는 `module.time_feature_mode: continuous_calendar14`입니다.
PFN 테이블의 시간 열은 아래 14개뿐이며, 기존 learned temporal features는 뒤에 그대로 붙습니다.

```text
index_normalized, elapsed_normalized,
minute_sin, minute_cos,
hour_sin, hour_cos,
day_sin, day_cos,
week_sin, week_cos,
month_sin, month_cos,
year_sin, year_cos
```

## Running coordinates

Context L행과 제공된 future query H행을 연결한 순서로 index를 `0..L+H-1`로 만듭니다.
Elapsed는 첫 context timestamp부터 실제 경과한 시간을 context의 **양수 인접 간격의 median**으로
나눈 값입니다. 미래 target이나 미래 간격으로 reference interval을 추정하지 않습니다.

각 running 열은 현재 episode의 알려진 context+query 전체에서 아래 식으로 정규화합니다.

```text
2 * (x - min(x_all)) / (max(x_all) - min(x_all)) - 1
```

범위가 0인 열은 0입니다. 양수 context 간격이 없어 reference를 정의할 수 없으면 명확한 오류를
냅니다. 전체 알려진 timestamp가 모두 같은 퇴화 사례에서는 elapsed를 0으로 처리합니다.

고정 길이 간격에서는 두 열이 일치합니다. 불규칙 간격, 월 길이, 윤년, DST에 따른 실제 시간
차이는 elapsed에 반영됩니다. 달력상의 매월/매년 sampling도 실제 기간이 같지는 않으므로
그 경우 index와 elapsed가 조금 다를 수 있습니다.

이 정의는 **현재 H와 알려진 query timestamp 집합에 의존**합니다. H를 줄이면 context의
running 값도 다시 계산합니다. Query 순서를 바꾸면 index는 새 행 순서를 따르고 elapsed는
각 실제 timestamp를 따릅니다. 이전 9/19차원 모드의 query-prefix 불변성을 새 모드에
그대로 요구하지 않습니다. 달력 12개 열은 query 분할·재정렬로 값이 바뀌지 않습니다.

## Continuous calendar phases

각 timestamp의 해당 period 시작과 다음 시작을 실제 달력에서 구합니다.
`phase = 2*pi*(timestamp-start)/(end-start)`의 sin/cos를 interleaved 순서로 만듭니다.

| period | 시작과 끝 |
|---|---|
| minute | 현재 분 시작 → 다음 분 시작; **1분 주기** |
| hour | 현재 시 시작 → 다음 시 시작; minute-of-hour 포함 |
| day | 현재 날짜 시작 → 다음 날짜 시작; time-of-day 포함 |
| week | 현지 월요일 00:00 → 다음 월요일 00:00 |
| month | 해당 월 1일 → 다음 월 1일 |
| year | 해당 연도 1월 1일 → 다음 연도 1월 1일 |

월별 28/29/30/31일, 윤년, 연말, ISO 월요일 경계와 부분 초를 처리합니다.
Timezone-aware 데이터는 같은 calendar timezone에서 경계를 구하고, 두 경계 사이 **실제 경과 시간**으로
나눕니다. 따라서 DST의 23/25시간 날짜도 반영됩니다. 시간대가 모호한 naive 입력을 임의의
timezone으로 해석하지 않습니다. CSV의 DST offset이 섞인 경우 `data.calendar_timezone`을
명시합니다. Naive CSV에 이 옵션을 주면 현지 시간으로 localize하고, aware CSV는 해당 zone으로
convert합니다. Future datetime이 주어졌으면 그 값을 사용하며 정규 시간표로 덮어쓰지 않습니다.

12개 calendar 열에는 테이블 생성 시 z-score, min-max, variance floor, masking,
feature selection, 상수 열 제거, 해상도별 제외를 적용하지 않습니다. 항상 원래 sin/cos 값을
그대로 포함합니다. 시간 단위 데이터의 minute/hour phase가 상수여도 유지합니다.
Raw integer year와 과거 19개 열은 새 모드에 추가하지 않습니다.

## Frontend and PFN table

14개 벡터를 `time_embedding: Linear(14,D)`와 time query의 `Linear(14,D)`에 직접 넣습니다.
이 raw 벡터에 LayerNorm을 적용하지 않습니다. 기존 hidden-space Transformer normalization,
per-channel memory, channel attention, time-query cross-attention, shared projection은 유지합니다.

```text
PFN X_t = [time14_t, flatten(learned_temporal_features_t)]
P = 14 + C * features_per_variable
```

`features_per_variable=4`이면 C7은 P42, C40은 P174, C160은 P654입니다.
PFN은 `(X_context, observed_context_labels, X_query)`를 받습니다. Future target은 loss/metric 전용입니다.

LimiX 원본 코드·가중치·내부 정규화는 바꾸지 않습니다. 알려진 비학습 시간 열의 불필요한
입력 미분만 기존 adapter 경계에서 끊으며, 값이나 열은 제거하지 않습니다. 새 모드의
`fixed_input_features=14`는 backbone identity와 worker 설정에 기록됩니다.
내부 정규화에서 ±100 clipping이 남으면 그대로 집계합니다. 이를 숨기기 위한 feature 제거나
내부 수식 변경은 하지 않습니다.

## Real data and synthetic fallback

실제 CSV는 제공된 날짜를 사용합니다. Minute/hour/day/week/month/year와 불규칙 입력에 같은
생성기를 사용합니다. ETTh 설정의 `require_hourly: true`는 별도 데이터 프로토콜 검사이므로
다른 frequency CSV에는 `false`로 설정합니다.

현재 TimePFN synthetic corpus에는 실제 datetime이 없고 `step_hours` mapping이 있습니다.
따라서 기존과 같은 `calendar_start`와 `elapsed_hours`로 pseudo-timestamp를 만듭니다.
기본값은 `2000-01-01 00:00:00`입니다. Target 생성, 변수 수, crop, noise, 고정 검증 manifest는
바꾸지 않습니다. 전체 timeline의 calendar12만 cache하고 running 두 열은 각 crop에서 새로 만듭니다.

`pseudo_timestamps(..., freq='MS'/'YS')`는 명시적인 calendar offset 기반 timeline도 지원합니다.
이 경우 호출자는 생성된 날짜에서 numeric elapsed도 구해야 하며 기존 한 시간 간격 grid를
혼합하면 안 됩니다. 긴 연도 timeline은 pandas의 초/마이크로초 해상도를 사용하고, 지원 범위를
넘기면 오류를 내며 날짜를 wrap하지 않습니다.

## Commands and compatibility

새 C40 설정은 `configs/experiment/synthetic_full40_continuous_calendar14_lr1e5.yaml`입니다.
학습률은 기존 실행과 같은 `1e-5`이며 이 변경에서 학습률 실험을 추가하지 않습니다.

```bash
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 4-7 python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_continuous_calendar14_lr1e5.yaml \
  --run runs/synthetic/c40_continuous14_new_run \
  --train-corpus /absolute/path/to/timepfn40_train \
  --validation-corpus /absolute/path/to/timepfn40_validation \
  --backbone-manifest /absolute/path/to/limix16m/manifest.json \
  --target-devices cuda:0 cuda:1 cuda:2 cuda:3
```

GPU 가시성은 기존처럼 `CUDA_VISIBLE_DEVICES` 또는 감독 launcher의 `--gpus`로 지정합니다.
`train_c40_channel.py --max-hours 100 --require-all-gpus`도 같은 새 config를 사용할 수 있습니다.
평가는 checkpoint에 저장된 mode를 자동으로 읽으므로 기존 `evaluate` 명령 형식은 유지됩니다.

기존 `relative` 9차원과 `running_calendar` 19차원 경로는 저장된 설정 그대로 로드·평가·재개합니다.
Selector가 없는 과거 checkpoint는 `relative`입니다. 새 기본값으로 과거 설정을 덮어쓰지 않습니다.
14차원 frontend는 Linear 입력 shape와 의미가 달라 기존 frontend 가중치를 직접 resume할 수 없습니다.
새 run에서 초기화하고, 원래 frozen LimiX manifest/weights는 그대로 재사용합니다.
실행 중인 기존 19차원 학습의 코드 경로와 run은 별도로 유지합니다.

## Integrated validation

단위·통합 테스트는 순서/차원, 고정·불규칙 running 값, 윤년·월말·연말·주·DST 경계,
calendar12 원본 보존, query-domain 재계산, future-target poisoning, freeze/gradient,
legacy load/resume와 schema mismatch를 검사합니다.

`scripts/diagnose_time14.py`는 기존 고정 검증 256개를 사용하여 19차원 이전 상태와 새 14차원
초기화 상태의 future query temporal RMS, total RMS, ratio, centered SVD effective rank와
native LimiX 정규화 전/후 clipping을 기록합니다. 14차원 모델은 아직 학습하지 않았으므로
이 비교를 예측 정확도 개선이나 같은 checkpoint 가중치의 비교로 해석하지 않습니다.
Native gradient 확인은 별도의 짧은 실제 CUDA update로 수행합니다. 이는 ablation 학습이 아닙니다.

### 2026-11-09 통합 측정

원본 고정 검증 manifest SHA256은
`8cc77154768b37d6e9025abda21c3fac932f540bd601bb4cc5e86df334fec943`입니다.
동일한 256개 trajectory/crop/noise를 사용한 CPU 진단이며, query는 cross-attention의
head 분할 전 Linear Q output에서 미래 96개 행만 측정했습니다. 각 episode에서 temporal mean을
뺀 RMS와 전체 RMS의 비율을 구한 후 평균했습니다. Effective rank는 centered Q의 squared
singular-value 확률에 대한 `exp(entropy)`입니다.

| 256개 episode 평균 | 기존 19D 초기 | 기존 19D best1250 | 새 14D 초기 seed0 |
|---|---:|---:|---:|
| Query temporal RMS | 0.011043 | 0.011047 | 0.221100 |
| Temporal RMS / total RMS | 1.8604% | 1.8613% | 47.5004% |
| Effective rank | 1.00755 | 1.00755 | 3.46102 |
| PC1 energy 비율 | 99.9185% | 99.9186% | 43.9745% |
| Native clipping 발생 episode | 130/256 | 130/256 | 0/256 |
| ±100으로 clipping된 query 값 | 18,036 | 18,036 | 0 |

기존 clipping은 ISO week sin/cos 각각 7,522개, month sin/cos 각각 1,496개였습니다.
새 모드는 metadata14뿐 아니라 learned suffix를 포함한 전체 P174 테이블에서도 이 고정 256개에
대한 clipping이 0개였습니다. 이것은 다른 해상도·다른 query에서도 clipping이 항상 없다는 뜻은
아닙니다. 내부 clipping 정책은 그대로 유지합니다.

모든 episode에서 calendar12 원본과 최종 테이블 prefix가 bitwise 일치했고, crop/noise/timestamp가
같음을 확인했습니다. 별도의 원본 **학습** corpus C40 episode에서 실제 frozen LimiX CUDA
loss/backward/AdamW 1회 update도 통과했습니다. 전체 40개 target의 loss=1.644192,
pre-clip gradient norm=55.4220이었으며 input/module gradient가 유한했고 frontend만 갱신됐습니다.
Backbone weight digest와 원본 vendor source hash는 동일했습니다.

Minute/hour/daily/weekly/monthly/yearly 및 irregular query 입력을 같은 frontend로 실행했고,
28/29/30/31일 월말, 윤년·연말·월요일 경계, New York DST, Santiago의 누락된 자정,
Lord Howe의 30분 DST 전환을 검사했습니다. 실제 연 단위 CSV와 pseudo timeline은
2000~3023년, subsecond phase는 nanosecond 입력까지 검사했습니다.

수치 변화는 새 표현의 query 구분과 전처리 현상을 보여줍니다. 새 14D는 아직 학습 전이며
이 결과에 MSE/MAE 정확도 향상이나 원인 분리 실험의 의미를 부여하지 않습니다.

최종 전체 회귀 테스트는 **642 passed, 5 warnings, 143.08초**였습니다. 경고 5개는 넓은 연도
범위 CSV 테스트에서 pandas가 날짜 형식을 자동 추론하지 못해 개별 파싱으로 전환한다는
알림입니다. 최종 실패 테스트는 없습니다. 초기 점검에서 확인한 legacy mock 인자 불일치,
editable install의 원래 worktree import, 미래 연도의 timezone/DST 처리 문제는 수정하거나
정확한 worktree 환경으로 다시 실행하여 통과했습니다.

실제 과거 checkpoint도 새 코드로 strict load했습니다. `relative` best7000은 9차원,
`running_calendar` best1250은 19차원으로 복원됐고 두 backbone 모두 frozen이었습니다.
기존 checkpoint의 상대 asset 경로는 해당 asset이 있는 원래 저장소 cwd에서 해석해야 합니다.
새 worktree에서는 train/validation corpus와 backbone manifest의 절대 경로를 지정합니다.

측정 산출물은 로컬 `runs/validation/time14_20261109_154834/`에 있습니다.
최종 고정 검증은 `fixed256_release/diagnosis.json`, `episodes.csv`,
`native_clip_columns.csv`이며 source/manifest/checkpoint SHA256과 실제 native 전처리 flag를
기록했습니다. `native_gradient.json`은 CUDA update,
`checkpoint_compatibility.json`은 과거 checkpoint 복원 결과입니다.
이 디렉터리는 대용량 checkpoint snapshot을 포함하므로 Git에는 올리지 않습니다.

전체 회귀 실행 환경은 아래와 같습니다. 실제 진단은 CPU 7 한 코어, CUDA 점검은 CPU 4~7과
비어 있던 물리 GPU 4 한 장을 잠깐 사용했습니다. 기존 19D 학습은 계속 GPU 0~3을 사용합니다.

```bash
PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
taskset -c 4 python -m pytest -q
```

새 14D 본학습은 시작하지 않았습니다. 기존 19D run의 checkpoint와 실행 코드는 별도
worktree에 유지합니다.
