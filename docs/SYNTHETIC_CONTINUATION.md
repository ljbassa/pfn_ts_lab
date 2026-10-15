# Frozen PFN-TS: synthetic-data continuation 실험

## 목적과 범위

기존 ETTh1+ETTh2 checkpoint에서 **모델 구조/PFN weight를 바꾸지 않고**
temporal 모듈에 synthetic forecasting episode를 추가하는 기존 통제 실험입니다.
현재 호환 경로는 `src/pfn_ts/synthetic/legacy/`와
`scripts/synthetic_continuation.py`입니다. 기본 synthetic 학습은
[README_SYNTHETIC.md](../README_SYNTHETIC.md)의 C160 synthetic-only 경로를 사용합니다.

**TimePFN checkpoint, architecture, convolution/patching, 학습용 trainer를 가져오지 않습니다.**
TimePFN의 LMC-Synth 아이디어를 데이터 공급원으로 사용합니다.

두 데이터 경로를 구분합니다.

1. `generate`: 논문 Algorithm 1 + 공개 KernelSynth kernel bank를 참고한 **독립 구현의 소규모 pilot**.
   저자 generator/전체 학습 corpus의 정확한 재현이 아닙니다.
2. `import-arrow`: 저자 코드에서 이미 생성한 **coregionalization Arrow**의 flattened target을 변환합니다.
   원본 schema는 `Dataset_GaussianPCoregionalization`의 `.reshape(-1, synthetic_length).T`로 확인했습니다.
   univariate `kernel-synth.py` 출력 Arrow를 이 importer에 바로 넣으면 안 됩니다.

여기서 `mode=synthetic`도 **기존 real-data checkpoint에서 synthetic으로 계속 학습하는 모드**입니다.
순수 synthetic-only pretraining 또는 ETTh1/ETTh2에 대한 zero-shot이라고 부르면 안 됩니다.
parent checkpoint, 그 이전 source datasets, SHA256을 계속 보존합니다.

## 설치

기존 프로젝트 루트에서 실행합니다.

```bash
python scripts/synthetic_continuation.py --help
python -m pytest -q tests/test_synthetic_extension.py
```

기본 generate/train에는 기존 NumPy, PyTorch만 필요합니다. 별도 TimePFN 전체 requirements를
설치하지 마세요. 공식 TimePFN requirements에는 Torch 2.2.1 / NumPy 1.23.5 등이 고정되어
있어 기존 정상 환경을 바꿀 수 있습니다. Arrow importer만 사용할 때는 `python -m pip install pyarrow`.

기존 LimiX 설치와 manifest를 사용합니다. continuation bank/runner는
`src/pfn_ts/synthetic/legacy/`에 보존하며, 기본 `synthetic` package는 C160 구현입니다.
**continuation checkpoint의 평가/재개는 `scripts/synthetic_continuation.py`**를 사용하세요.
새 run의 `start.pt`는 random B1이 아니라 이미 학습된 parent입니다.

## 1. 작은 bank로 생성 과정 확인

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/synthetic_continuation.py generate \
  --out assets/synthetic/lmc_smoke_seed3100 \
  --train-count 16 --val-count 4 --length 256 --channels 7 \
  --seed 3100 --workers 2

python scripts/synthetic_continuation.py audit-bank \
  --bank assets/synthetic/lmc_smoke_seed3100
```

본 pilot:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/synthetic_continuation.py generate \
  --out assets/synthetic/lmc_pilot_seed3101 \
  --train-count 2048 --val-count 128 --length 512 --channels 7 \
  --independent-fraction 0.2 --step-hours 1 \
  --seed 3101 --workers 4
```

이 corpus에는 [2048,512,7] train trajectory와 [128,512,7] validation trajectory가 있습니다.
단순 value array 용량은 약 30 MiB입니다. 로그/manifest가 추가됩니다.
GP covariance 계산은 CPU의 cubic-time dense Cholesky를 사용하므로 먼저 작은 bank를 확인하세요.
workers를 늘리면 동시에 사용하는 메모리도 증가합니다. `OPENBLAS_NUM_THREADS=1`을 권합니다.

각 trajectory에서 임의의 192개 구간을 잘라 앞96/뒤96으로 나눕니다. 다른 trajectory 사이를
이어 붙이지 않습니다. 한 trajectory의 모든 crop/channel은 동일 split에만 들어갑니다.
train/val은 SeedSequence의 split namespace부터 다르게 생성합니다.
future labels는 loss만 사용하며 R, model input normalization, synthetic loss scale에는 들어가지 않습니다.

### Pilot prior의 정확한 차이

- periodic/linear/RBF/RationalQuadratic/white/constant kernel 및 공개 parameter bank를 사용합니다.
- 1~5개 kernel을 더하거나 곱해 GP covariance를 만듭니다.
- 수치 안정성과 극단적 amplitude 방지를 위해 **알려진 prior covariance의 평균 대각원소**로 나눕니다.
  미래 realization으로 표준화하는 것이 아닙니다. 원본 amplitude 분포와는 다릅니다.
- Cholesky jitter 1e-8~1e-5를 사용하며 적용량을 기록합니다. 실패한 sample을 몰래 대체하지 않습니다.
- latent count는 Weibull(shape=1.5, scale=3.5)를 ceil하여 [min(2,C),C]로 제한합니다.
- Dirichlet concentration은 [0.1,5]에서 뽑습니다. 이 두 범위는 **pilot 제안값**, 검증한 저자 기본값이 아닙니다.
- 80%는 latent들의 비음수 convex mixture, 20%는 독립 GP channel입니다.
- TimePFN 논문은 길이1024/160변수/대규모 corpus 및 independent-first 학습을 사용합니다.
  현재 7변수/512길이/작은 bank와 균일 샘플링은 그 실험 재현이 아닙니다.
- train/val sampler는 선택적으로 N(1,0.1)의 multiplicative noise를 각 crop에 적용합니다.
  고정 validation seed 덕분에 모든 run에서 같은 validation noise/episode를 사용합니다.
- 초기에는 시간 간격 1시간, L=96,H=96,C=7을 유지해 데이터 효과만 비교합니다.

## 2. 동일한 parent에서 두 조건 시작

아래 PARENT를 서버의 실제 공동학습 checkpoint로 맞추세요.

```bash
export CUDA_VISIBLE_DEVICES=4
export PARENT=runs/ett_extension/h1h2_select_h2_seed0/best.pt
export BANK=assets/synthetic/lmc_pilot_seed3101

DEVICE=cuda:0 SEED=0 UPDATES=4096 \
  bash scripts/run_synthetic_controls.sh
```

수동으로는:

```bash
python scripts/synthetic_continuation.py train \
  --init-from "$PARENT" --mode real \
  --sources ETTh1 ETTh2 --select-on ETTh1 ETTh2 \
  --bank "$BANK" --updates 4096 --seed 0 --device cuda:0 \
  --run runs/synthetic_extension/real_u4096_seed0

python scripts/synthetic_continuation.py train \
  --init-from "$PARENT" --mode mixed --synthetic-fraction 0.5 \
  --sources ETTh1 ETTh2 --select-on ETTh1 ETTh2 \
  --bank "$BANK" --updates 4096 --seed 0 --device cuda:0 \
  --run runs/synthetic_extension/mixed_u4096_seed0
```

- 두 arm은 같은 학습된 parent에서 시작하고 optimizer는 동일하게 새로 시작합니다.
- real: 4096 real updates. mixed: 2048 real + 2048 synthetic updates.
- real source는 ETTh1/ETTh2를 균등 교대합니다.
- real-only와 mixed의 real episode 순서는 같은 prefix를 사용합니다.
- PFN은 전부 freeze; 새 모듈만 같은 lr=1e-4로 업데이트합니다.
- 원래 real loss는 각 dataset train-split std MSE 그대로입니다.
- synthetic loss는 **그 episode context std**로 나눈 MSE, std floor0.05입니다.
  따라서 50% update가 gradient magnitude까지 정확히50%라는 뜻은 아닙니다. source별 loss와 grad를 확인하세요.
- real과 synthetic validation metric은 서로 다른 척도이므로 합쳐 비교하지 않습니다.
- 기본 선택 metric: ETTh1/ETTh2 validation standardized MSE의 macro mean.
- validation은 매256 update, source마다 고정240개 분산된 origin입니다.
  `--val-origins 0`은 모든 stride1 validation입니다. 모든 비교군에 같이 적용하세요.
- 같은 bank를 real-only에도 전달하면 synthetic val 진단을 공통으로 계산하지만 synthetic gradient update는 하지 않습니다.
- `start.pt`도 best 후보. best가 warm_start이면 continuation에서 개선을 못 한 것입니다.
- test를 학습 중 열지 않습니다.

이 데이터 효과 실험에서는 mixed가 나빠져도 'synthetic 자체가 무용하다'고 단정하지 마세요.
real exposure가 절반이므로 필요하면 mixed8192와 real8192를 함께 추가하세요.

### 선택적인 synthetic-only continuation

```bash
python scripts/synthetic_continuation.py train \
  --init-from "$PARENT" --mode synthetic --bank "$BANK" \
  --select-on ETTh1 ETTh2 --updates 4096 --seed 0 --device cuda:0 \
  --run runs/synthetic_extension/synthetic_u4096_seed0
```

이것도 parent의 ETTh1+ETTh2 학습·선택 노출이 남습니다. 독립적인 foundation 실험에는
새 모듈을 초기화한 뒤 real holdout을 사용하지 않는 별도 사전학습 프로토콜이 필요합니다.
독립적인 synthetic-only 학습 명령은 [README_SYNTHETIC.md](../README_SYNTHETIC.md)를 보세요.

### 재개

같은 명령을 유지하면서 총 예산만 늘리고 `--resume .../last.pt`를 추가합니다.

```bash
python scripts/synthetic_continuation.py train \
  --init-from "$PARENT" --mode mixed --synthetic-fraction 0.5 \
  --sources ETTh1 ETTh2 --select-on ETTh1 ETTh2 --bank "$BANK" \
  --updates 8192 --seed 0 --device cuda:0 \
  --run runs/synthetic_extension/mixed_u4096_seed0 \
  --resume runs/synthetic_extension/mixed_u4096_seed0/last.pt
```

예산이 변경됐다는 사실은 기록됩니다. 같은 실험으로 숨기지 마세요.
parent/bank/protocol이 바뀌면 재개를 거부합니다.

## 3. 평가

먼저 validation, test는 방법과 checkpoint 선택을 마친 뒤 명시적으로 실행하세요.

```bash
python scripts/synthetic_continuation.py evaluate \
  --checkpoint runs/synthetic_extension/mixed_u4096_seed0/best.pt \
  --datasets ETTh1 ETTh2 --split val --stride 1 --device cuda:0 \
  --out runs/synthetic_extension/eval/mixed_val_seed0

# 동일하게 real-only checkpoint도 평가. 최종 선택 후:
for MODE in real mixed; do
  python scripts/synthetic_continuation.py evaluate \
    --checkpoint "runs/synthetic_extension/${MODE}_u4096_seed0/best.pt" \
    --datasets ETTh1 ETTh2 --split test --allow-test --stride 1 --device cuda:0 \
    --out "runs/synthetic_extension/eval/${MODE}_test_seed0"
done
```

현재 제공본에서는 이미 학습한 feature table 경로를 유지합니다. B0/B1을 다시 정의하지 않습니다.
이어서 test가 아닌 independent domain/holdout을 준비해야 foundation 일반화의 주장이 가능합니다.
기존 ETT summarize는 아래 결과에도 쓸 수 있지만 상세 continuation metadata는 각 metrics.json을 함께 보관하세요.

```bash
python scripts/ett_experiments.py summarize \
  --root runs/synthetic_extension/eval --out runs/synthetic_extension/summary.csv
```

## 4. 이전 continuation importer에서 공식 TimePFN 생성물 사용

아래 importer는 기존 continuation 실험 재현용이며 channel/row subset을 사용합니다.
전체 C160 및 두 공식 데이터 계열을 사용하는 현재 경로와 확인된 공식 source recipe는
[TIMEPFN_OFFICIAL_SOURCE.md](TIMEPFN_OFFICIAL_SOURCE.md)에 있습니다.


최초 continuation addon 검증 때는 GitHub tree/clone 접속 실패로 LMC 생성 인자를
확인하지 못했습니다. 이후 pinned source를 확인했으며 generation shell script는
확인되지 않았습니다. 현재 생성 명령은 위 공식 source 문서를 따르세요.

현재 PFN 환경에 upstream requirements 전체를 설치하지 말고 별도 환경에서 생성하세요.
공식 저장소에서 가져올 때 revision을 기록하세요.

```bash
git clone --filter=blob:none --sparse https://github.com/egetaga/TimePFN.git vendor/timepfn_prior
cd vendor/timepfn_prior
git sparse-checkout set synthetic_data_generation data_provider
git rev-parse HEAD > ../../artifacts/timepfn_prior_revision.txt
find synthetic_data_generation -maxdepth 1 -type f -print
cd ../..
```

공식 coregionalization Arrow를 생성한 다음 다음 명령으로 가져옵니다.
여기의 `/path/to/...arrow`는 사용자가 생성한 파일 경로입니다.

```bash
python -m pip install pyarrow
python scripts/synthetic_continuation.py import-arrow \
  --files /path/to/coregionalized_data.arrow \
  --length 1024 --channels 7 --max-series 2048 --val-count 128 \
  --out assets/synthetic/official_lmc_subset
```

그 후 `--bank assets/synthetic/official_lmc_subset`만 바꾸면 됩니다.
160개 전체 channel을 즉시 PFN target으로 반복하지 않고, trajectory별7개를 뽑아 비용을 통제합니다.
context와 future에는 같은 channel subset을 사용합니다.

Importer는 official coreg row의 flattened `[C,T]`를 `[T,C]`로 바꿉니다.
NaN/Inf를 미래값으로 채우거나 다른 trajectory들을 연결하지 않습니다.
훈련/검증은 전체 simulation row 단위로 분리합니다. upstream이 같은 latent path를 다른 row에
재사용했다면 그 latent 계열도 한 split에만 배치해야 합니다. importer의 checksum/중복 검사가
숨은 latent 공유까지 인증하는 것은 아닙니다.

## 결과 해석 기준

- mixed > real-only, source/holdout 모두 개선: synthetic prior 다양성 확대를 먼저 진행.
- synthetic loss만 개선, real validation 악화: prior mismatch/forgetting 의심; 혼합비/정규화/lag dynamics 검토.
- real-only도 같은 정도 개선: 추가 optimization budget의 이득일 수 있음.
- 둘 다 정체, synthetic의 소수 고정 episode조차 못 맞힘: gradient, feature bottleneck,
  decoder/마지막 PFN block 적응을 별도 통제 실험으로 점검.
- MSE만 남는 큰 오차는 horizon/variable별 검토. MAE와 MSE의 차이만으로 원인을 확정하지 않기.

TimePFN LMC의 고정 convex mixing은 실제 모든 dynamics를 대표하지 않습니다.
정적 mixture에서 개선이 없다고 synthetic 접근 전체를 부정하지 마세요. 이후 signed/lagged coupling,
regime switching 또는 DynLMC류를 **별도 prior family**로 추가하는 실험이 가능합니다.

## 검증 범위

[SYNTHETIC_VERIFICATION.md](SYNTHETIC_VERIFICATION.md) 참고. 실제 LimiX GPU 학습/성능 개선은 이 환경에서 실행하지 않았습니다.
`debug_ridge` 테스트 점수를 forecasting 성능으로 보고하지 않습니다.
