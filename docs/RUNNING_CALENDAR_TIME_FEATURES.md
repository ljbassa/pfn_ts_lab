# Running index + calendar time features

이 문서는 기존 **19차원 `running_calendar` checkpoint 호환 모드**를 설명합니다.
새 기본 14차원 모드는 [CONTINUOUS_CALENDAR14.md](CONTINUOUS_CALENDAR14.md)를 참고하세요.

이 브랜치의 새 실험은 `module.time_feature_mode: running_calendar`를 사용합니다.
시간 feature는 **running index 2개 + calendar feature 17개 = 19개**입니다.
기존 상대 시간 표현은 `relative` 모드로 유지하며, 저장된 설정에 selector가 없는
기존 체크포인트도 `relative`로 읽습니다.

## 정확한 열 순서와 계산

아래 표의 각 주기 성분은 `sin(2πv/P)`, `cos(2πv/P)` 순서로 들어갑니다.
분·시간 등은 해당 timestamp의 정수 성분을 사용하며 하위 단위의 소수를 합치지 않습니다.
예를 들어 15시 30분의 시간 성분은 15, 분 성분은 30입니다.

| 열 인덱스 | 이름 | 값 또는 위상 `v` | 주기 `P` |
| --- | --- | --- | --- |
| 0 | `t_index` | 원본 시계열의 관측 순번, 0부터 시작 | 숫자 그대로 |
| 1 | `t_elapsed` | 원본 시계열 시작부터 실제 경과 시간 | 시간(hour) 단위 그대로 |
| 2, 3 | `second_sin`, `second_cos` | 분 안에서의 초, 0–59 | 60 |
| 4, 5 | `minute_sin`, `minute_cos` | 시간 안에서의 분, 0–59 | 60 |
| 6, 7 | `hour_sin`, `hour_cos` | 하루 안에서의 시간, 0–23 | 24 |
| 8, 9 | `weekday_sin`, `weekday_cos` | 월요일=0, …, 일요일=6 | 7 |
| 10, 11 | `day_of_month_sin`, `day_of_month_cos` | 월 안에서의 날짜 − 1 | 해당 월의 일수, 28/29/30/31 |
| 12, 13 | `day_of_year_sin`, `day_of_year_cos` | 연중 날짜 − 1 | 평년 365, 윤년 366 |
| 14, 15 | `iso_week_sin`, `iso_week_cos` | ISO 8601 주차 − 1 | 해당 ISO 연도의 주 수, 52 또는 53 |
| 16, 17 | `month_sin`, `month_cos` | 월 − 1, 0–11 | 12 |
| 18 | `year` | 달력 연도, 예: 2026 | 숫자 그대로 |

`t_index`, `t_elapsed`, `year`는 원본 19차원 시간 feature와 최종 PFN feature table에서
나누거나 중심화하지 않습니다. 아래의 학습용 time embedding/query 경로에는 별도의
수치 안정화가 적용되며, 원본 feature의 정의와 값은 그대로 유지합니다.
연말·연초의 ISO 연도는 달력 연도와 다를 수 있습니다. 주차의 분모는 **ISO 연도**를
따르고, 마지막 `year` 열은 timestamp의 **달력 연도**를 사용합니다.
각 열 이름은 [`RUNNING_CALENDAR_FEATURE_NAMES`](../src/pfn_ts/data/calendar.py)에 정의되어 있습니다.

`t_elapsed = (timestamp - series_start).total_seconds() / 3600`입니다.
첫 행을 0으로 시작하는 ETTh1의 1시간 간격 데이터에서는 `t_index == t_elapsed`입니다.
30분 간격이면 순번 1의 elapsed 값은 0.5이고 불규칙 간격에서는 실제 시간 차이를 따릅니다.
Context, query, train/val/test split 또는 crop 경계에서 두 running 값을 다시 0으로 만들지 않습니다.
Query의 순번도 원본 시계열의 미래 시점에 대응하는 순번으로 이어집니다.

## CSV 날짜와 ETTh1/ETTh2

[`SeriesTable.read`](../src/pfn_ts/data/episodes.py)는 CSV의 `date`를
`pd.to_datetime(..., errors='raise')`로 읽습니다.
ETTh1의 `2016-07-01 00:00:00` 형식을 그대로 지원합니다.
전체 데이터의 실제 날짜로 19차원 표를 만든 뒤 각 episode의 context/query 구간을 잘라 씁니다.
시간은 고유하고 오름차순이어야 하며, ETTh 설정의 `require_hourly`가 켜져 있으면
인접 timestamp 사이의 간격도 1시간이어야 합니다.

달력 성분은 입력 timestamp의 시각과 timezone을 따릅니다. 자동으로 UTC로 변환하거나
timezone이 없는 ETTh 날짜를 서버 timezone으로 해석하지 않습니다.
Timezone이 있는 입력에서는 달력 성분이 해당 timezone의 현지 시각을 따르고,
elapsed는 실제 timestamp 차이로 계산합니다.

ETTh의 매시 정각 데이터에서는 초·분 성분이 항상 0이므로 해당 sin 열은 0,
cos 열은 1입니다. 일부 짧은 윈도에서는 월·연도 등의 열도 일정합니다.
고정된 열도 제거하지 않고 항상 같은 19개 열 순서를 유지합니다.
미래 날짜와 순번은 알려진 시간 정보이며 미래 관측값이나 정답은 feature 계산에 사용하지 않습니다.

## Synthetic trajectory의 달력 기준점

Synthetic corpus에는 실제 달력 날짜가 없으므로 `data.calendar_start`라는 인공 기준점을 사용합니다.
기본값은 문자열 **`2000-01-01 00:00:00`**입니다. 각 trajectory의 timestamp는
`calendar_start + elapsed_hours`로 정하며, 기준점은 각 trajectory 시작에 공통으로 적용합니다.
이는 synthetic 생성기가 실제 날짜의 달력 효과를 학습용 값에 반영했다는 의미는 아닙니다.

[`synthetic_time_features`](../src/pfn_ts/data/calendar.py)가 전체 trajectory에 대해
`[T,19]` 표를 한 번 만들고, [`CorpusBank`](../src/pfn_ts/synthetic/corpus.py)와
legacy [`SyntheticBank`](../src/pfn_ts/synthetic/legacy/bank.py)가 crop에 맞춰 자릅니다.
예를 들어 원본 trajectory의 행 인덱스 100에서 시작한 crop은 `t_index=100`부터 시작합니다.
`time_step_hours=0.5`이면 그 행의 elapsed는 50입니다.
훈련·검증은 같은 `calendar_start`를 사용하며 새 모드의 checkpoint identity에도 이를 기록합니다.

## 입력 규약과 feature table 크기

`ForecastInputs`에는 기존 값·시간 tensor 외에 다음 두 optional 필드가 있습니다.

```python
ForecastInputs(
    z_context,             # [B,L,C], 관측값
    t_context,             # [B,L], 전체 시계열 시작부터 elapsed hours
    t_query,               # [B,H], 알려진 미래 시점의 elapsed hours
    time_features_context=psi_context,  # [B,L,19]
    time_features_query=psi_query,      # [B,H,19]
)
```

개별 episode에서는 배치 축 없이 `[L,19]` / `[H,19]`를 저장하고,
`collate_episodes`가 배치 축을 추가합니다. `.to(device)`, 채널 선택, query prefix 검사에서도
이 시간 메타데이터를 유지합니다. `running_calendar` 모드는 정렬된 19차원 메타데이터를
요구하며, 숫자 elapsed tensor만으로 실제 달력을 추정하지 않습니다.
`relative` 모드는 메타데이터 없이 기존 3개 tensor만으로도 동작합니다.

`TemporalPFN.make_features`가 메타데이터를 feature generator에 넘기며,
새 `RunningCalendarTimeFeatures`가 이를 FP32로 사용합니다.
값/시간 embedding → 변수별 시간 attention → 관측 시점별 채널 attention →
시간 query cross-attention → 변수당 `p=4` projection 흐름은 유지합니다.
마지막 공통 feature table은 `P = d_psi + C*p`입니다.

`running_calendar` 모드에서는 **학습하는 time embedding과 시간 query의 Q projection에
들어가는 복사본에만**, 각 시점의 19개 성분을 대상으로 parameter-free `LayerNorm(19)`를
적용합니다. 연도 2000과 큰 global index가 attention을 포화시켜 gradient가 0이 되는
문제를 막기 위한 계산입니다. 학습하는 affine parameter는 없으며, 시점별로 독립적으로
정규화하므로 다른 시점이나 미래 정답을 참조하지 않습니다.
최종 `x(t)=[psi(t); learned_features(t)]`의 `psi(t)`에는 정규화하기 전의 원본 19개 값을
그대로 붙입니다. 따라서 요청한 `t_index`, 실제 elapsed hours, 숫자 연도는 PFN 입력에서
유지되고, 기존 `relative` 경로의 계산은 바뀌지 않습니다.

| 변수 수 `C` | `running_calendar`, `d_psi=19` | 기존 `relative`, `d_psi=9` |
| --- | ---: | ---: |
| ETTh1/ETTh2: 7 | 47 | 37 |
| C40 | 179 | 169 |
| C160 | 659 | 649 |

B0는 learned feature 없이 선택한 시간 feature만 사용하므로 새 모드에서 `P=19`입니다.

### Native PFN의 고정 달력 열 gradient

Hourly 데이터의 초·분·연도처럼 일정한 열은 native LimiX의
`sqrt(variance) + epsilon` 전처리에서 forward는 유한해도 variance=0의 미분이
정의되지 않을 수 있습니다. 메모리 제한 학습은 공통 X 전체를 임시 gradient leaf로
만들기 때문에, 학습하지 않는 달력 열에도 이 미분을 요청하게 됩니다.

새 `running_calendar`의 B1/B2 LimiX adapter는 native core에 들어가기 직전에
**앞의 고정 달력 19개 열만 detach**합니다. 19개 값과 순서, native forward와
pretrained weight는 그대로 유지하며, 학습하는 feature suffix와 frontend parameter에는
기존 gradient 경로를 유지합니다. 고정 달력 열의 공통-X gradient는 0이며,
학습하는 열의 NaN/Inf 검사는 계속 엄격히 수행합니다.
이 설정은 `fixed_input_features=19`로 backbone identity에 기록하고 target-parallel
worker에도 전달합니다. 저장된 사용자 설정을 바꾸지 않으며, 기존 `relative` adapter의
기본값 0 경로와 identity는 유지합니다. B0는 학습하는 frontend가 없어 이 guard를 사용하지 않습니다.

## 설정과 기존 체크포인트

[`configs/module/basic.yaml`](../configs/module/basic.yaml)은 새 실험의 시간 모드를
`running_calendar`로 지정합니다. Synthetic 기준점 기본값까지 함께 적으면 다음과 같습니다.

```yaml
module:
  time_feature_mode: running_calendar
data:
  calendar_start: '2000-01-01 00:00:00'  # synthetic 설정에 적용
```

Synthetic CLI에서 다음과 같이 모드와 기준점을 명시할 수 있습니다.
이 명령은 설정만 검사하며 학습을 시작하지 않습니다.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
taskset -c 3 python scripts/synthetic_experiments.py check-config \
  --config configs/experiment/synthetic_full40_channel_96.yaml \
  --set module.time_feature_mode=running_calendar \
  --set 'data.calendar_start="2000-01-01 00:00:00"'
```

별도 worktree에서는 현재 디렉터리의 코드를 사용하는지도 확인해야 합니다.
기존 Conda 환경의 editable 설치가 `main` 디렉터리를 가리킬 수 있으므로,
브랜치의 `scripts/synthetic_experiments.py`처럼 자신의 `src` 경로를 추가하는 스크립트를
실행하거나 일반 Python import 전에 다음과 같이 경로를 지정합니다.
기존 main 환경을 다시 설치할 필요는 없습니다.

```bash
cd /path/to/pfn_ts_lab-calendar-running
export PYTHONPATH="$PWD/src"
```

기존 9차원 실험을 새 설정으로 만들 때는 `--set module.time_feature_mode=relative`를 사용합니다.
이 모드는 마지막 관측 시각 기준 상대 시간과 `[6,24,168,720]`시간의 sin/cos를 사용하며
`time_scale_hours=96`을 유지합니다. 저장된 설정에 `time_feature_mode`가 없는 체크포인트도
자동으로 이 기존 모드를 사용하므로 기존 평가·같은 run 재개가 가능합니다.

19차원 모드는 time embedding과 query projection의 입력 크기를 바꿉니다.
따라서 기존 9차원 frontend checkpoint를 19차원으로 바로 resume하거나 frontend 전체를
가져올 수 없으며, **새 run에서 19차원 frontend를 새로 학습**해야 합니다.
원래 pretrained PFN을 불러오는 절차는 유지합니다.
이 브랜치에서 만든 새 실험과 기존 검증 보고서는 시간 모드를 구분해 비교해야 합니다.

주요 코드: [`data/calendar.py`](../src/pfn_ts/data/calendar.py),
[`data/episodes.py`](../src/pfn_ts/data/episodes.py),
[`modules/time.py`](../src/pfn_ts/modules/time.py),
[`modules/temporal.py`](../src/pfn_ts/modules/temporal.py),
[`model.py`](../src/pfn_ts/model.py),
[`synthetic/runner.py`](../src/pfn_ts/synthetic/runner.py).


## 100시간 C40 새 학습

[`synthetic_full40_running_calendar_100h_lr1e5.yaml`](../configs/experiment/synthetic_full40_running_calendar_100h_lr1e5.yaml)은
기존 C40/96→96/channel-attention 설정을 계승하며, 19차원 frontend를 update 0부터 새로 학습합니다.
Frozen LimiX, 모든 40개 target, FP32, batch 1, accumulation 4, task chunk 4,
256개 고정 synthetic validation episode와 기존 checkpoint 선택 규칙을 유지합니다.
기존 9차원 frontend checkpoint의 resume 또는 가중치 초기화는 사용하지 않습니다.

시작 learning rate는 **고정 `1e-5`**입니다. 기존 C40 초기 `1e-4`보다 10배 낮고,
기존 재개 구간의 `3e-5`보다 3배 낮은 보수적인 시작값이며, 새 frontend에서 튜닝해 검증한
최적값이나 안정성 보장은 아닙니다. `scheduler.name: none`으로 두고 gradient clipping 1.0을
유지합니다. `--start-cosine-decay`는 같은 run의 재개용 옵션이므로 새 실험에는 쓰지 않습니다.

Conda의 `pfn-ts` 환경에서 저장소 루트를 작업 디렉터리로 사용합니다.
설정의 corpus와 LimiX manifest 경로는 기존 profile의 `assets/...` 상대 경로를 그대로 계승하므로,
해당 작업 디렉터리에서 준비된 원본 자산을 읽을 수 있어야 합니다.

```bash
cd /path/to/pfn_ts_lab-calendar-running
conda activate pfn-ts
export PYTHONPATH="$PWD/src"
RUN="runs/synthetic/c40_calendar19_96x96_100h_lr1e5_$(TZ=Asia/Seoul date +%Y%m%d_%H%M%S)"
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
taskset -c 0-3 python -u scripts/train_c40_channel.py \
  --config configs/experiment/synthetic_full40_running_calendar_100h_lr1e5.yaml \
  --gpus 0 1 2 3 --require-all-gpus \
  --min-free-gib 32 --samples 3 --sample-interval 1 \
  --max-hours 100 --run "$RUN"
```

`--gpus 0 1 2 3`은 `nvidia-smi`의 물리 GPU 번호이며, `--require-all-gpus`는 네 GPU가
모두 메모리·동일 하드웨어 검사를 통과해야 실행되도록 합니다. 한 개라도 부적합하면
GPU 수를 줄여 실행하지 않고 출력 파일을 만들기 전에 실패합니다.
선택된 GPU는 여유 메모리 순으로 정렬되고 UUID로 고정되므로 물리 번호와 내부
`cuda:0..3`의 순서는 다를 수 있습니다. 매핑은 `.launch.json`에 기록합니다.
각 GPU에서 3회 측정한 최소 여유 메모리가 32 GiB 이상이어야 하며, 이 검사는 메모리 예약이 아닙니다.
CPU affinity는 자식 worker에도 상속되어 전체 실행이 지정한 최대 4개 CPU core 안에서 동작합니다.

설정과 GPU 매핑만 확인하려면 같은 명령에 `--dry-run`을 추가합니다.
`--smoke`는 별도의 새 `--run` 경로에서 한 번의 update와 2개 검증 episode로 제한하고,
최대 15분 안에 종료하도록 감독합니다. 새 실험의 기본 update 상한은 1,000,000이며,
100시간 실행에서는 elapsed-time budget이 종료를 결정합니다.

Launcher가 학습 자식 프로세스를 시작한 시점부터 초기화와 검증을 포함해 시간을 잽니다.
100시간 설정은 **99시간 30분에 새 update 시작을 멈추고**, 진행 중 update와 최종 검증·저장을
완료할 여유를 30분 남깁니다. 99시간 58분에는 학습 parent에 SIGINT를 보내고,
100시간에는 남은 학습 프로세스 그룹 전체를 강제로 종료합니다.
20시간 이하의 기존 실행 예산과 기본값 20시간은 유지합니다.

학습 stdout/stderr는 화면과 `RUN.log`에 함께 저장되며, `RUN.launch.json`에는 PID,
GPU 매핑, deadline과 최종 종료 상태를 기록합니다. 긴 실행은 `tmux` 또는 `nohup` 등으로
launcher 프로세스를 유지해야 합니다. 이 launcher는 실패한 run을 자동 재개하지 않습니다.
