# PFN-TS Lab — ETTh1 / frozen pretrained PFN 실험

관측 시계열에서 **공통 temporal feature table**을 만들고, 같은 pretrained scalar PFN에 target column을 하나씩 주는 실험 프로젝트입니다. 이전 사용자 코드에 의존하지 않는 새 프로젝트입니다. **실제 backbone 구현과 weight는 공식 LimiX 저장소에서 별도로 가져옵니다.**

이 브랜치의 새 실험은 **정규화된 running 2개 + 연속 달력 sin/cos 12개, 총 14차원** 시간 표현을 기본으로 사용합니다. 실제 timestamp와 달력 경계를 사용하고, raw 14개에 LayerNorm을 적용하지 않습니다. 기존 9/19차원 checkpoint는 저장된 모드로 읽습니다. 생성식·timezone·synthetic fallback·설정과 호환성은 [14차원 시간 feature 가이드](docs/CONTINUOUS_CALENDAR14.md)를 참고하세요.

## 현재 구현 및 검증 상태

- 새 temporal module, dataset/split, training/evaluation, B0/B1/B2, freeze 정책, checkpoint와 테스트를 구현했습니다.
- LimiX-16M용 **미분 가능한 single-core adapter와 설치 검증 스크립트**를 포함했습니다. 일반 `.predict()` wrapper를 호출하지 않습니다.
- 이 배포본을 만든 환경에서는 **CPU unit test 25개와 debug end-to-end 저장/재개/평가를 실행**했습니다. Python 3.13.5 / PyTorch 2.10.0+cpu 환경입니다.
- **실제 LimiX checkpoint 로딩, Python 3.12/Torch 2.9.1 GPU 설치 조합, ETTh1 학습은 여기서 실행하지 못했습니다.** 아래 bootstrap과 smoke가 설치 환경에서 실제 strict-load/backward 검증을 수행합니다. 통과하지 못하면 학습을 진행하지 않습니다.
- `debug_ridge`는 테스트용 미분 가능 ridge 모델이며 **PFN이 아닙니다**. 테스트 fixture도 ETTh1이 아닙니다. PFN 성능 결과로 해석하지 마세요.
- 기본 결과는 LimiX의 **FP32 regression core, deterministic feature randomness, dropout off**에 대한 것입니다. 공식 predictor의 ensemble/retrieval까지 재현하는 benchmark가 아닙니다.

자세한 검증 범위: [docs/VERIFICATION.md](docs/VERIFICATION.md).

## 1. 독립 환경에서 시작

아래는 Linux + NVIDIA GPU 연구 서버를 전제로 한 예시입니다. GPU 드라이버는 별도로 정상 설치되어 있어야 합니다. 이 프로젝트는 시스템 CUDA/driver를 바꾸지 않습니다. CPU는 프로젝트 unit test에 사용할 수 있습니다.

```bash
unzip pfn_ts_lab.zip
cd pfn_ts_lab

conda env create -f environment.yml
conda activate pfn-ts
bash scripts/install.sh cu126

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
```

같은 이름의 conda 환경이 이미 있으면 삭제하지 말고 `conda env create -n pfn-ts-fresh -f environment.yml`처럼 새 이름을 사용하세요. Conda 없이 Python 3.12가 있다면 `python3.12 -m venv .venv && source .venv/bin/activate` 후 같은 install script를 실행해도 됩니다.

Conda 환경은 `PYTHONNOUSERSITE=1`로 `~/.local`의 기존 Python 패키지를 제외합니다. 이전 설정으로 만든 `pfn-ts` 환경에서 의존성 충돌이나 `libcudnn.so.9` 로딩 오류가 발생했다면 `conda env config vars set -n pfn-ts PYTHONNOUSERSITE=1`을 실행하고, `conda deactivate` 후 `conda activate pfn-ts`로 다시 활성화한 다음 설치 스크립트를 재실행하세요.

`install.sh`는 Python 3.12, Torch 2.9.1 및 의존성을 설치합니다. `cu126` 대신 `cu128`, `cu130`, `cpu`를 받을 수 있습니다. 사용 가능한 wheel과 driver의 호환성은 공식 Torch 안내 [S4]를 확인하세요. 별도 `flash-attn` 빌드는 하지 않습니다. PyTorch SDPA 기반 호환 구현을 사용하며, 기본은 정확성 우선 FP32입니다.

`requirements-tested-range.txt`는 **범위 제약이지 완전한 lockfile은 아닙니다**. 실제 설치 버전은 `artifacts/pip-freeze.txt`와 `artifacts/environment.json`에 기록합니다. 이 둘을 실험과 함께 보관하세요.

## 2. ETTh1과 공식 LimiX 준비

```bash
python scripts/download_data.py
# 공식 LimiX 라이선스를 읽은 뒤 명시적으로 동의하여 실행합니다.
python scripts/bootstrap_limix.py --device cuda:0 --accept-limix-license
```

- 데이터: 공식 ETDataset의 revision을 고정하고 ETTh1 CSV와 출처/SHA를 저장합니다.
- 모델: 공식 16M checkpoint SHA를 검사합니다. 모델 weight는 ZIP에 포함하지 않았습니다.
- **LimiX-2M / LimiX-2 / 다른 checkpoint용 설치기가 아닙니다.** 현재 설치기는 검토한 공식 LimiX-16M blob만 허용합니다.
- loader/code와 checkpoint가 맞지 않으면 `tf_mlp_layer_type` 등에 추측값을 넣지 않습니다. 공식 코드 revision과 조상 revision을 검사하고 **strict weight load + 실제 입력 gradient probe**를 통과한 revision만 선택합니다.
- 다운로드/호환성 검사 실패 시 상세 내용은 `assets/checkpoints/limix16m/resolution_report.json`과 `probe_*.log`에 남습니다. 다른 weight나 random model로 대체하지 않습니다.
- 설치 후 full commit, checkpoint hash, source hash를 manifest로 고정합니다. 이후 upstream `main`을 자동 업데이트하지 않습니다.

코드와 checkpoint의 호환 revision을 이미 알고 있다면 `--revision <FULL_OFFICIAL_COMMIT>`으로 그 revision만 검사할 수 있습니다. `strict=False`나 임의 architecture default로 에러를 숨기지 마세요. 라이선스/출처: [docs/SOURCES.md](docs/SOURCES.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

> 기존 코드의 `utils`/`model` 패키지와 충돌하지 않도록 이 새 프로젝트의 새 Python process에서 실행하세요. bootstrap manifest에 자산의 절대 경로가 기록됩니다. 설치 후 프로젝트를 이동했다면 경로만 덮어쓰지 말고 자산을 별도로 백업한 뒤 새 위치에서 재설치·probe하여 provenance를 다시 만드세요.

## 3. 데이터 경계와 backward부터 검증

```bash
pfn-ts audit --config configs/experiment/etth1_basic.yaml
pfn-ts inspect-backbone --config configs/experiment/etth1_basic.yaml
pfn-ts smoke --config configs/experiment/etth1_basic.yaml
```

GPU를 제한하려면 새 shell에서 `export CUDA_VISIBLE_DEVICES=4`처럼 설정하고, 프로그램 안에서는 `cuda:0`을 사용하세요. 설정하지 않았을 때 `cuda:0`은 기본 GPU입니다.

통과 기준:

- train/val/test **target index 교집합이 모두 0**;
- frozen backbone parameter/persistent buffer가 변하지 않음;
- 새 모듈 전체에 연결된 finite gradient가 존재함;
- PFN 입력 `X_context`, `X_query` 양쪽에 nonzero finite gradient가 흐름;
- 평가 시 같은 입력의 반복 예측이 일치함;
- query 길이를 바꾼 prefix 차이를 숨기지 않고 기록함.

`model.forward()`는 관측값·알려진 시각·선택한 시간 모드의 메타데이터를 담은 `ForecastInputs`를 받습니다. 새 `continuous_calendar14` 모드는 `time_features_context`/`time_features_query`를 사용하며, 미래 정답 `target`은 별도 `EpisodeBatch` 필드로 trainer/evaluator에만 전달합니다.

## 4. 소수 train episode에서 학습 신호 확인

```bash
pfn-ts train --config configs/experiment/etth1_basic.yaml \
  --set run.output_dir=runs/overfit_check \
  --set training.overfit_episodes=8 \
  --set training.epochs=20 \
  --set training.steps_per_epoch=16 \
  --set training.patience=20
```

train split의 고정 8개 episode를 반복합니다. loss가 줄어드는지와 gradient만 점검하고, 이 결과를 forecasting 일반화 성능으로 보고하지 않습니다. train episode별 미래 정답은 loss에 사용됩니다. **금지하는 것은 val/test 정답의 training 유입과 episode의 미래 정답을 feature 생성에 사용하는 것**입니다.

## 5. B2 본 학습 — 새 모듈만 업데이트

```bash
bash scripts/run_b2.sh 0 cuda:0
# 또는 모든 설정을 직접 전달:
# pfn-ts train --config configs/experiment/etth1_basic.yaml
```

기본값: ETTh1 7개 변수, L=96/H=96, d=64, 4 heads, temporal block 1개, 변수별 learned feature 4개, shared linear, AdamW lr=1e-4, batch=1. **한 epoch는 256개의 sampled-origin optimizer step**이며 train window 전체를 정확히 한 번 순회한다는 뜻이 아닙니다. 30 epoch / patience 5는 출발점입니다.

train은 validation만 평가합니다. test 평가를 호출하지 않으며, config에서 `allow_test`를 바꾸어도 training entry point가 이를 끕니다. 체크포인트는 validation MSE로 선택합니다.

- `initial.pt`: B2와 같은 초기화의 B1
- `best.pt`: validation-best, 초기화도 후보에 포함
- `last.pt`: 재개용 model/optimizer/RNG

**`best.pt`의 epoch가 -1 / phase가 initial이면 학습이 초기 validation을 이기지 못한 것입니다.** 이를 학습 성공으로 해석하면 안 됩니다.

```bash
# 기존 run 전체를 유지한 채 epochs를 늘려 재개:
pfn-ts train --config configs/experiment/etth1_basic.yaml \
  --set training.epochs=40 \
  --resume runs/etth1_B2_seed0/last.pt
```

재개는 같은 run 폴더에서 수행합니다. 파일 하나만 다른 폴더로 가져오면 best/initial/history의 provenance가 끊기므로 거부합니다. 다른 seed/config는 새 output directory로 시작하세요.

## 6. 같은 조건의 B0/B1/B2 validation 비교

```bash
bash scripts/evaluate_suite.sh 0 val cuda:0
python scripts/plot_results.py \
  --run runs/etth1_B2_seed0 \
  --comparison runs/comparison/seed0
```

| 실험 | 입력 | 학습 |
|---|---|---|
| B0 | 고정 time feature만 | 없음; 같은 PFN 고정 |
| B1 | B2와 동일한 구조의 초기 learned feature | 없음; B2의 initial.pt 사용 |
| B2 | 학습된 learned feature | 새 모듈만 학습 |

`scripts/evaluate_suite.sh`는 기본 ETTh1 96→96/frozen 설정용입니다. 실험 구조를 변경했다면 B0 config도 동일한 normalization/split/L/H/seed로 맞추고 CLI를 직접 호출하세요. naive baseline은 추가 sanity check일 뿐 새 모델의 결과가 아닙니다.

## 7. 설정을 확정한 뒤 test를 명시적으로 열기

```bash
bash scripts/evaluate_suite.sh 0 test cuda:0 --allow-test
pfn-ts summarize --root runs/comparison --out runs/comparison/summary.csv
```

test는 `--allow-test` 없이는 거부합니다. 이 flag가 연구자의 반복적인 test 튜닝을 물리적으로 막는 것은 아니므로, validation으로 설계를 확정한 뒤 사용해야 합니다.

주요 출력:

```text
runs/etth1_B2_seed0/
  config.json                 # 병합/override가 반영된 실제 설정
  environment.json            # Python/Torch/CUDA/package 정보
  backbone.json               # adapter, code/weight hash, 실행 방식
  split_audit.json
  preflight.json
  initial.pt / best.pt / last.pt
  history.csv                 # train/val MSE, grad norm, memory 등
  training_summary.json       # best epoch/phase, test_evaluated=false
runs/comparison/seed0/B2_test/
  metrics.json                # train-scaled MSE/MAE + raw MSE/MAE
  predictions.npz             # raw-unit pred/truth, origins
  per_horizon.csv
  per_variable.csv
  origins.csv
```

오차의 scaling은 모두 **train split에서 구한 변수별 std**를 사용합니다. 입력 생성용 정규화는 별도의 **episode context-only mean/std**입니다. 둘을 섞지 않습니다. 평가 origin stride는 기본 24입니다. 모든 비교군에 같은 stride를 적용하며, 논문의 stride-1 숫자와 그대로 동일하다고 주장하지 않습니다.

seed를 바꾸어 본 학습을 반복할 수 있습니다. `run_b2.sh 1`, `run_b2.sh 2`는 별도 run 폴더를 만듭니다. summary CSV를 비교할 때 split/L/H/stride/debug_only/phase를 확인하세요.

## 8. 나중에 바꿀 때 손댈 곳

- 새 E/attention/projection: `src/pfn_ts/modules/temporal.py`
- 시간 feature만 수정: `src/pfn_ts/modules/time.py`
- 새 데이터셋: data YAML, 필요하면 별도 SeriesTable adapter
- freeze→부분 fine-tuning: policy YAML
- 다른 PFN: `ScalarBackbone` adapter 구현 하나 + backbone YAML/registry

```bash
# 같은 새 모듈, LimiX 마지막 block+regression head만 학습:
pfn-ts train --config configs/experiment/etth1_partial.yaml
# 전체 backbone 학습 정책 예시 (실제 메모리/gradient 검증부터):
pfn-ts train --config configs/experiment/etth1_basic.yaml \
  --set policy.mode=full --set run.output_dir=runs/etth1_full_seed0
```

부분/전체 fine-tuning 정책은 코드로 구현되어 있지만 **실제 LimiX GPU 학습은 미검증**입니다. 새 정책마다 smoke를 먼저 실행하세요. TabPFN/TabICL native adapter는 이 배포본에 아직 포함하지 않았습니다. `name`만 바꾸어 즉시 작동한다고 주장하지 않습니다. Adapter 계약과 예시는 [docs/BACKBONES.md](docs/BACKBONES.md)를 보세요.

## 9. 길이를 바꾸는 실험

```bash
pfn-ts evaluate --checkpoint runs/etth1_B2_seed0/best.pt \
  --split val --lookback 48 --horizon 192 --device cuda:0
```

새 head가 필요하지 않습니다. 다만 96→96으로만 학습한 모델의 48→192 결과는 **학습하지 않은 길이 조합 stress test**이지 범용 예측 성능의 보장이 아닙니다. 미래 시점들의 계산을 나누어도 예측을 다음 입력으로 넣는 AR는 사용하지 않습니다.

더 자세한 설계: [ARCHITECTURE](docs/ARCHITECTURE.md) · [EXPERIMENT](docs/EXPERIMENT.md) · [BACKBONES](docs/BACKBONES.md) · [VERIFICATION](docs/VERIFICATION.md) · [SOURCES](docs/SOURCES.md).

160-variable 공식 TimePFN prior에서 새 temporal module을 처음부터 학습하고 같은 가중치를
7-variable ETTh에 평가하는 독립 경로는 [README_SYNTHETIC.md](README_SYNTHETIC.md)에
설정·데이터 준비·학습·재개·평가 명령을 설명합니다. 기본 package는
`src/pfn_ts/synthetic/`, CLI는 `scripts/synthetic_experiments.py`입니다.
기존 continuation checkpoint는 `synthetic/legacy/`와
`scripts/synthetic_continuation.py`로 지원합니다.
이번 구현의 CPU 테스트와 실제 C160 LimiX GPU 1-update 측정은
[FRESH_SYNTHETIC_VERIFICATION](docs/FRESH_SYNTHETIC_VERIFICATION.md)에 기록합니다.
