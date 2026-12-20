# Full160 synthetic-only experiment

> **이 브랜치의 시간 모드:** 새 YAML 실험의 기본값은 `module.time_feature_mode=continuous_calendar14`이며, 정규화된 running index 2개와 continuous calendar sin/cos 12개를 합쳐 `d_psi=14`를 사용합니다. 기본 synthetic 달력 기준점은 `data.calendar_start='2000-01-01 00:00:00'`입니다. `P=14+4*C`이므로 C40=174, C160=654, ETTh 7개 변수=42입니다. 기존 `running_calendar`는 19차원, selector가 없는 체크포인트는 `relative` 9차원을 유지합니다. 이 문서의 기존 실행·probe·검증 기록에서 659/47, 649/37 등은 해당 실행에 저장된 시간 모드 수치입니다. 새 14차원 frontend는 새 run에서 학습하세요. [열 정의·검증·호환성 가이드](docs/CONTINUOUS_CALENDAR14.md).

The canonical `src/pfn_ts/synthetic/` package implements this synthetic training entry point. It replaces the previous default continuation package; existing continuation loaders are retained under `synthetic/legacy/`. By default it initializes the temporal encoder, channel interaction block, time-query cross-attention block and shared projection from the architecture configuration and seed, and loads the original pretrained tabular PFN manifest. Explicit `--init-from` supports selective weight transfer with matching module architecture and a new training policy; `--resume` retains exact same-run optimizer/sampler/RNG continuation. Source normalization statistics are never imported into model inputs. Real-trained parents require an explicit non-strict configuration and retain their exposure provenance.

## Select a synthetic prior

The existing trainer supports the following generators and opt-in event paths.
All reuse the calendar14 frontend, context-only normalization, prediction backbone
and shared training/resume interface. Select the matching configuration; the
source corpus files remain unchanged.

| Selection | Configuration / interface | Details |
| --- | --- | --- |
| Original TimePFN GP/LMC | [Mixed-length clean config](configs/experiment/synthetic_continuous14_shape_calendar.yaml); omit `prior` or use `prior.name: legacy` | Existing imported corpus, C7/16/24/40 and L96/192/336/512 mixtures |
| ApolloPFN-inspired | [Apollo config](configs/experiment/synthetic_apollopfn_like_shape_calendar.yaml), `prior.name: apollopfn_like` | Local prototype; [generator and commands](docs/APOLLOPFN_PRIOR.md) |
| Chronos-2-style | [Chronos config](configs/experiment/synthetic_chronos2_style_calendar14_mixed.yaml), `prior.name: chronos2_style` | Local reference; [generator and commands](docs/CHRONOS2_STYLE_IMPLEMENTATION_REPORT.md) |
| Random events | [A/B/C/D launcher](configs/ablations/README.md), event enabled in arms B/D | Events overlay the original corpus; seasonal residual is a separate model option |
| Conditional events v1 | [v1 config](configs/conditional_events/conditional_v1.yaml) | [v1 launcher and commands](configs/conditional_events/README.md) |
| Conditional events v2 | [v2 mixed-length MSE config](configs/conditional_events/conditional_v2_shape_mse.yaml) | [v2 launcher and commands](configs/conditional_events/README_V2.md) |
| Conditional v2 + global hold | [Global-hold MSE config](configs/conditional_events/conditional_v2_global_hold_shape_mse.yaml) | Clean 50%, five event families 10% each, random all-channel hold for 4–64 steps |

Apollo and Chronos are independently implemented inspired/reference generators,
not the upstream models or verified reproductions of their pretraining recipes.
The current Chronos training adapter uses all C40 channels and rejects
`data.channel_mix`; its length mixture remains enabled. Conditional v2 requires
at least three visible channels and its clean episodes include a normal carrier
and quiet-window selection, so they differ from original GP/LMC clean episodes.

After preparing the dependencies, original PFN assets and any required imported
corpus as described below, check the selected configuration without training:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
CPU_CORE=0  # Choose one CPU core allowed on this host.
taskset -c "$CPU_CORE" python scripts/synthetic_experiments.py check-config --config configs/experiment/synthetic_chronos2_style_calendar14_mixed.yaml
```

For a new run, select an available GPU and a new output directory. This example
uses one visible GPU; a multi-GPU run must list its logical `--target-devices`
and use an appropriately bounded CPU affinity.

```bash
GPU_INDEX=4  # Check GPU availability and choose an authorized device.
CUDA_VISIBLE_DEVICES="$GPU_INDEX" taskset -c "$CPU_CORE" \
  python -u scripts/synthetic_experiments.py train --config configs/experiment/synthetic_chronos2_style_calendar14_mixed.yaml \
  --run runs/synthetic/my_selected_prior --device cuda:0 --target-devices cuda:0 \
  --max-updates 50000
```

Keep the prior and configuration fixed for exact same-run `--resume`. The
global-hold preset enables that event from the start of a **new** run. Adding
global hold to an existing v2 checkpoint uses the guarded prior-stage transition
documented in the v2 guide; changing YAML during ordinary resume is rejected.

Datasets, pretrained weights, checkpoints and generated experiment outputs are
external assets; see the preparation steps below and the linked generator guides.

## Event priors and seasonal residuals

The shared trainer supports separate opt-in event paths. The original corpus files
remain unchanged; the selected adapter generates events before cropping, and event
metadata stays outside model inputs.

- [Event/seasonal A/B/C/D interface](configs/ablations/README.md):
  `scripts/run_ablation.py` selects one independent arm for inspection, training,
  resume or evaluation. Seasonal residuals are explicitly configured.
- [Conditional events v1](configs/conditional_events/README.md):
  `scripts/run_conditional_events.py` uses an observed driver and preserves the
  original unconditional path as a separate control.
- [Conditional events v2](configs/conditional_events/README_V2.md):
  `scripts/run_conditional_events_v2.py` uses reusable system mechanisms, repeated
  events and fixed event validation panels. Global observed holds and guarded
  prior-stage checkpoint transitions are implemented in
  `synthetic/global_hold.py` and `synthetic/prior_stage.py`.

Versioned files include the model, shared training/evaluation code, event generators,
configuration templates, launchers and regression tests. This publication excludes
datasets, model weights, run directories, generated reports and local prediction
archives. New generated outputs are ignored; previously tracked history is unchanged.
Per-run research snapshots under `runs/` remain separate from these shared interfaces;
they are not imported by the standard trainer.

The default configuration is `configs/experiment/synthetic_full160.yaml`: frozen PFN, FP32, L=96, H=96, C_train=160, p=4, d_psi=14 (`continuous_calendar14`), episode batch 1, target chunk 1, 50,000 optimizer updates, validation/save every 500, accumulation 1 and disabled early stopping. Explicit `module.time_feature_mode=running_calendar` and `relative` retain the historical d_psi=19 and d_psi=9 representations. That update budget is a user-selected budget, not a TimePFN paper budget. Large generation and training are explicit commands and are never launched by a test or by setup.

길이 혼합 학습은 `--length-mode short|long|both` 또는 `--length-pairs 96-96 256-96 672-192`로 선택합니다. `short`는 96-96/96-192/96-336, `long`은 256-96/672-192, `both`는 다섯 조합을 사용합니다. 기존 길이 1024 corpus를 그대로 사용할 수 있습니다. C40 실험 설정, 기존 checkpoint에서 시작하는 방법, 길이별 검증 및 CPU 모의 학습은 [길이 혼합 학습 가이드](docs/LENGTH_MIXTURE_TRAINING.md)를 참고하세요.

## C40 channel attention: 96→96 고정, 최대 20시간

`configs/experiment/synthetic_full40_channel_96.yaml`은 기존 C40 train/validation corpus를 사용해
새 channel-attention 모듈을 처음부터 학습합니다. 기존 모듈 checkpoint를 자동으로 가져오지 않습니다.
관측/예측 길이는 모두 96이며, correlated/independent window를 처음부터 함께 샘플링합니다.
Frozen LimiX, FP32, batch 1, gradient accumulation 4, LR `1e-4`, target chunk 4를 사용합니다.
기존 C40 비교 조건인 고정 validation 256개와 250-update 검증 간격을 유지하고, `last.pt`는
10 updates마다 저장합니다. 충분히 큰 update 상한을 두고 실행 시간으로 종료합니다.

```bash
# GPU 상태와 실행 계획만 확인합니다.
python scripts/train_c40_channel.py --dry-run

# 실제 C40 데이터와 선택된 GPU들로 1 update 및 소규모 검증을 실행합니다.
python scripts/train_c40_channel.py --smoke

# 별도 새 run에서 본학습을 시작합니다.
python scripts/train_c40_channel.py --max-hours 20
```

Launcher는 물리 GPU **1, 2, 3, 7**만 후보로 확인합니다. 기본으로 1초 간격 3회 측정에서
free memory가 계속 **32 GiB 이상**인 GPU만 선택하며, GPU utilization은 선택 조건에 넣지 않습니다.
선택된 UUID를 `CUDA_VISIBLE_DEVICES`에 넣고, 하나의 학습 run에서 target task를 병렬 처리합니다.
메모리 검사는 실행 직전 상태에 대한 것이며, 다른 프로세스의 이후 할당까지 예약하지는 않습니다.

20시간 실행에서는 내부 학습 budget을 19시간 50분으로 설정해 마지막 검증 시간을 남깁니다.
19시간 58분에도 실행 중이면 학습 부모에 SIGINT를 보내 저장·종료를 요청하고,
20시간에는 남은 자식 프로세스 그룹을 종료합니다. 강제 종료 시에는 마지막으로 저장이 완료된
checkpoint가 남습니다. `--smoke`는 1 update/누적 1/검증 2개, 최대 15분의 별도 run입니다.

Run 경로는 서울 시각 timestamp로 생성하며 `--run`으로 직접 지정할 수도 있습니다.
학습 로그는 실행 중인 터미널/tmux 화면에 바로 출력되며 `<run>.log`에도 함께 저장합니다.
GPU 선택·실행 기록은 `<run>.launch.json`에 저장합니다.
기존 run이나 로그를 덮어쓰지 않습니다.

## Model and objective

Each observed channel first passes through the shared value/time encoder and temporal block. A channel interaction block then attends across channels at each observed timestamp, before time-query cross-attention and shared projection. The channel count comes from `batch.inputs.z_context.shape[-1]`, not ETTh column configuration. The generated feature table remains `x(t)=[psi(t);x^(1)(t);...;x^(C)(t)]`: with p=4, the new default has P_train=654 (C160) and P_eval=42 (C7); `running_calendar` retains 659 and 47, and `relative` retains 649 and 37. Full-channel profiles use no channel subsampling, input-feature clipping, fixed 160-channel output layer, CNN/patching weight, artificial 160-channel ETTh padding or autoregressive rollout. The explicit mixed-channel profile below selects channel subsets while preserving the same time metadata.

All prediction backends, including PFN, expose the same multi-output interface: `[B,L,P], [B,L,C], [B,H,P] -> [B,H,C]`. The PFN backend internally batches scalar regression tasks; each task still receives all P=654 features in the new default C=160 configuration (659 with `running_calendar`, 649 with `relative`). The exact two-stage VJP computes the feature-generator graph once, backpropagates each PFN target chunk into detached differentiable X leaves, accumulates dL/dX and backpropagates it through the original feature graph once. A trainable PFN also accumulates its parameter gradients across these chunks; a frozen front skips its VJP. PFN activation graphs are released per chunk through the backend's iterator. Native vector modules such as MLP use ordinary backward. Loss in both cases is the sum of all context-std-scaled squared errors divided by B*H*C, with std floor `module.context_std_eps` (default 0.001). The final small chunk uses its actual element count. Optimizer stepping and clipping of all trainable parameters occur after all targets and all accumulation microbatches. Frozen parameters retain input derivatives.

`global_update` counts successful optimizer steps. A finite strict improvement updates `best.pt`, even when smaller than early-stopping `min_delta`; ties retain the earlier best. `initial.pt` is step 0, and can also be the selected best with phase `initial`. `last.pt` contains the latest completed update and optimizer/sampler/RNG resume state. Disabled early stopping runs to max_updates even if validation worsens. Enabled patience counts validations against a separate min_delta anchor. Nonfinite loss/validation is fatal. A final non-periodic validation runs once. Supported LR policies are `training.scheduler.name: none` and `cosine`; unsupported schedulers and AMP fail explicitly. An explicit cosine transition can continue an existing constant-LR run as described below.

## PFN fine-tuning, 모듈 교체, 앞단/뒷단 선택 학습

공통 구조는 `관측값 → feature_generator → prediction backbone → [B,H,C] 예측`입니다. `B`는 배치, `L`은 관측 길이, `H`는 예측 길이, `C`는 채널 수, `P`는 생성된 feature 수입니다. 실제 미래 정답은 loss 계산에만 사용합니다.

| 설정 | 앞단 feature generator | 뒷단 PFN/MLP |
| --- | --- | --- |
| `policy.feature_mode=trainable`, `policy.mode=frozen` | 학습 | 고정 (기존 기본값) |
| `policy.feature_mode=trainable`, `policy.mode=full` | 학습 | 전체 학습 |
| `policy.feature_mode=frozen`, `policy.mode=full` | 고정 | 전체 학습 |
| `policy.feature_mode=frozen`, `policy.mode=head` | 고정 | 출력 head만 학습 |
| `policy.mode=last_blocks` | feature_mode에 따름 | 마지막 N blocks + head 학습 |

`training.lr`는 앞단 학습률, `policy.pfn_lr`는 뒷단 학습률입니다. 이름은 기존 호환을 위해 유지하며 MLP에도 적용됩니다. `last_blocks`의 N은 `policy.last_n_blocks`입니다. 일반 plugin의 `head`/`last_blocks`는 모듈이 `adaptation_modules(mode, last_n)`을 구현한 경우 사용할 수 있습니다. 양쪽을 모두 고정한 학습 설정은 오류로 처리합니다.

**체크포인트 사용법:** `--init-from`은 새 `--run`에서 가중치를 가져오고 update 0부터 시작합니다. optimizer, sampler, RNG, best-selection은 새 실험으로 초기화합니다. `--load-parts both`(기본값), `features`, `backbone`으로 가져올 부분을 선택하고, 학습 대상은 위 policy로 별도로 지정합니다. `--config` 생략 시 원본 synthetic 체크포인트 설정을 상속합니다. 앞단을 가져올 때 `module` 설정이 같아야 하며, 뒷단을 가져올 때 backend identity와 가중치 구조가 같아야 합니다. PFN→MLP 교체에는 `features`를 사용합니다.

아래 명령은 저장소 루트에서 `pfn-ts` 환경을 활성화한 뒤 실행합니다. `SOURCE`는 사용할 기존 체크포인트로 바꾸고, 각 `--run`은 새 디렉터리를 사용합니다. 원본이 cosine run이어도 새 실험은 아래처럼 `scheduler.name=none`으로 명시해서 이전 update 구간을 상속하지 않도록 합니다. `--max-updates 1000`은 이 새 실험에서 1,000 updates입니다. fine-tuning은 frozen PFN보다 GPU 메모리가 더 필요하므로 예시는 PFN chunk 1로 시작합니다.

```bash
conda activate pfn-ts
SOURCE=runs/synthetic/full40_lr0.0001_a4_k16_u40000_s0/last.pt

# 1. 기존 앞단과 PFN 가중치를 로드해서 양쪽을 함께 학습
python -u scripts/synthetic_experiments.py train \
  --init-from "$SOURCE" --load-parts both \
  --run runs/synthetic/full40_joint_finetune --device cuda:0 --max-updates 1000 \
  --set policy.feature_mode=trainable --set policy.mode=full \
  --set training.lr=0.0001 --set policy.pfn_lr=0.00001 \
  --set training.scheduler.name=none \
  --target-chunk-size 1 --set backbone.task_chunk_size=1

# 2. 기존 앞단을 고정하고 PFN만 학습
python -u scripts/synthetic_experiments.py train \
  --init-from "$SOURCE" --load-parts both \
  --run runs/synthetic/full40_pfn_only --device cuda:0 --max-updates 1000 \
  --set policy.feature_mode=frozen --set policy.mode=full \
  --set policy.pfn_lr=0.00001 --set training.scheduler.name=none \
  --target-chunk-size 1 --set backbone.task_chunk_size=1

# 3. 기존 앞단을 고정하고 PFN 자리에 새 linear 모듈을 넣어서 학습
python -u scripts/synthetic_experiments.py train \
  --init-from "$SOURCE" --load-parts features \
  --run runs/synthetic/full40_linear_only --device cuda:0 --max-updates 1000 \
  --set backbone.name=mlp --set 'backbone.mlp_hidden_dims=[]' \
  --set backbone.checkpoint_tasks=false \
  --set policy.feature_mode=frozen --set policy.mode=full \
  --set policy.pfn_lr=0.0001 --set training.scheduler.name=none
```

3번에서 `policy.feature_mode=trainable`로 바꾸면 기존 앞단도 함께 학습합니다. `backbone.mlp_hidden_dims=[64,64]`는 GELU hidden layers를 가진 MLP입니다. 반대로 fine-tuning한 뒷단을 고정하고 앞단만 학습하려면 해당 체크포인트를 `--load-parts both`로 로드하고 `feature_mode=trainable`, `mode=frozen`을 지정합니다. 재학습된 PFN은 이후 고정하더라도 학습된 가중치 전체를 계속 저장합니다.

중단한 새 실험을 그대로 이어갈 때는 해당 디렉터리의 `last.pt`로 재개합니다. 재개 시 학습 대상이나 backend를 바꾸려면 다시 새 run과 `--init-from`을 사용합니다.

```bash
python -u scripts/synthetic_experiments.py train \
  --run runs/synthetic/full40_linear_only \
  --resume runs/synthetic/full40_linear_only/last.pt \
  --device cuda:0 --max-updates 2000
```

ETT/legacy run 체크포인트의 가중치도 가져올 수 있습니다. 이 경우 `--config configs/experiment/synthetic_full40.yaml` 등 대상 synthetic 설정을 명시하고, 원본과 같은 `module` 설정 및 `--set strict_synthetic=false`를 지정합니다. 원본의 실제 데이터 노출 이력은 새 체크포인트에 남으며 synthetic-only 모델로 재분류하지 않습니다.

### 바로 실행할 수 있는 linear/MLP 예제

[scripts/mlp_smoke.py](scripts/mlp_smoke.py)는 작은 C20/L8/H4 테스트 corpus를 만들고 **linear 모듈과 앞단을 3 updates 학습**합니다. 외부 데이터나 PFN 체크포인트가 필요 없고 CPU에서 실행됩니다. PyArrow는 `pfn-ts`의 synthetic 환경 의존성입니다. `--out`은 아직 없는 디렉터리를 지정합니다.

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/mlp_smoke.py \
  --out artifacts/mlp_smoke_linear

# hidden layers를 추가한 MLP
conda run --no-capture-output -n pfn-ts python -u scripts/mlp_smoke.py \
  --out artifacts/mlp_smoke_hidden --hidden-dims 32 32
```

결과는 `<out>/run/{initial.pt,best.pt,last.pt,history.csv,training_summary.json}`에 저장됩니다. `<out>/train_corpus`, `validation_corpus`, `raw`는 이 테스트가 만든 작은 데이터입니다. 이는 기능 확인용 무작위 fixture이며 예측 성능 실험 결과가 아닙니다.

이미 준비한 C40 corpus에서 앞단과 linear 모듈을 처음부터 학습하는 설정 파일도 제공합니다:

```bash
python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_mlp.yaml \
  --run runs/synthetic/full40_linear_from_scratch --device cuda:0 --max-updates 1000
```

### 코드 위치와 사용자 모듈 연결

| 파일 | 역할 |
| --- | --- |
| [src/pfn_ts/model.py](src/pfn_ts/model.py) | `predict_normalized()`가 종류 분기 없이 동일한 backend API 호출, 앞단 freeze와 optimizer groups 관리 |
| [src/pfn_ts/backbones/base.py](src/pfn_ts/backbones/base.py) | 공통 multi-output 규약, PFN 내부 task 분할·반복·결합, 학습 정책 |
| [src/pfn_ts/backbones/limix.py](src/pfn_ts/backbones/limix.py) | `forward_scalar()`가 실제 PFN core 실행, 외부 `forward()`는 multi-output |
| [src/pfn_ts/modules/temporal.py](src/pfn_ts/modules/temporal.py) | 변수별 과거 시간축 Transformer와 시간 query cross-attention |
| [src/pfn_ts/backbones/mlp.py](src/pfn_ts/backbones/mlp.py) | `SharedMLPBackbone`, linear/MLP 예제와 `make_mlp` factory |
| [src/pfn_ts/backbones/plugin.py](src/pfn_ts/backbones/plugin.py), [registry.py](src/pfn_ts/backbones/registry.py) | 일반 `torch.nn.Module` factory 연결 |
| [src/pfn_ts/synthetic/optimization.py](src/pfn_ts/synthetic/optimization.py) | scalar PFN chunk별 역전파와 multi-output 전체 역전파 |
| [src/pfn_ts/synthetic/checkpoints.py](src/pfn_ts/synthetic/checkpoints.py), [runner.py](src/pfn_ts/synthetic/runner.py) | 선택 로딩, fine-tuned backend 저장/복원, 새 실험/재개 |
| [configs/backbone/mlp.yaml](configs/backbone/mlp.yaml), [configs/experiment/synthetic_full40_mlp.yaml](configs/experiment/synthetic_full40_mlp.yaml) | MLP 모듈 설정 / C40 실험 설정 |

새 모듈은 다음 함수 규약을 갖는 `nn.Module`이면 됩니다. PFN 전용 클래스 상속은 필요 없습니다. factory 함수의 인자는 `backbone.factory_kwargs`로 전달합니다.

```python
def forward(self, x_context, y_context, x_query):
    # x_context: [B,L,P], 관측 시점의 생성된 features
    # y_context: [B,L,C], 관측값만으로 정규화한 실제 과거 값
    # x_query:   [B,H,P], 미래 시점에 대해 생성된 features
    # 반환: 정규화 공간에서의 예측 [B,H,C]
    ...
```

```yaml
backbone:
  name: plugin
  factory: your_package.your_module:make_model
  factory_kwargs: {lookback: 96, hidden_dim: 64}
  output_mode: multi_output
policy:
  feature_mode: frozen
  mode: full
  pfn_lr: 0.0001
```

PFN도 위와 동일한 입력과 출력을 사용합니다. `ScalarBackbone`은 `MultiOutputBackbone`을 상속하고, 내부에서만 `[B,L,C]`를 `B*C`개의 scalar task로 바꿉니다. `backbone.task_chunk_size`개씩 같은 PFN을 호출한 결과를 원래 순서로 모아 `[B,H,C]`를 반환합니다. 채널마다 PFN 가중치를 복제하지 않습니다. `predict()`는 동일한 forward에 activation checkpoint 설정을 적용하는 실행 함수이며 `model.py`는 이 함수만 호출합니다.

기존 일반 `nn.Module` scalar plugin은 `output_mode: scalar`를 그대로 쓸 수 있습니다. plugin 자체의 `[K,L,P], [K,L], [K,H,P] → [K,H]` 호출은 adapter 안으로 감춰지므로, factory가 반환한 backbone의 외부 규약도 항상 multi-output입니다. 직접 작성한 `ScalarBackbone` subclass는 기존 scalar `forward()` 구현을 `forward_scalar()`로 옮겨야 합니다. 기존 PFN·MLP 체크포인트의 parameter 경로와 identity는 유지하여 가중치 변환 없이 불러옵니다.

메모리를 제한하는 synthetic 학습에서는 `iter_task_predictions()`가 같은 전체 입력 3개를 받아 내부 PFN 결과를 chunk별로 제공합니다. 학습 코드는 각 chunk의 loss/backward 후 다음 chunk를 요청합니다. PFN의 반복 호출과 입력 task 구성은 모두 backbone 내부에서 수행합니다. MLP에는 `target_chunk_size`가 적용되지 않고 전체 채널을 한 번에 처리합니다. 사용자 모듈이 C/H/P를 고정하면 해당 크기만 사용할 수 있습니다.

```python
# PFN 또는 MLP: 동일한 입력, 동일한 출력
features, z, stats = model.make_features(inputs)
prediction_normalized = model.backbone.predict(
    features.x_context,  # [B,L,P]
    z,                   # [B,L,C]
    features.x_query,    # [B,H,P]
)
prediction = stats.denormalize(prediction_normalized)  # [B,H,C]
```

예제 MLP는 각 채널의 L개 관측값, 생성된 context/query features의 평균·RMS를 입력으로 하는 shared network입니다. `hidden_dims=[]`는 이 입력에 적용되는 단일 `nn.Linear`입니다. 한 번의 forward로 모든 `[B,H,C]` 값을 계산하며 **L만 고정**, C/H/P는 가변이므로 같은 가중치로 C40→C7 평가도 가능합니다. 열 정보를 pooling하는 간단한 baseline이므로 PFN과 같은 표현력이나 성능을 가정하지 않습니다.

### Temporal Transformer의 의미

`temporal.py`의 `TransformerEncoderLayer`는 **관측한 과거 시점들을 서로 참고하게 만드는 블록 하나**입니다. `TransformerEncoder(layer, n_layers)`는 그 구조를 n_layers개 쌓습니다. 여러 층은 각각 별도 parameter를 갖습니다. 현재 C40 실험의 D=64, A=4, n_layers=1을 예로 들면 다음과 같습니다.

| 인자 | 의미 |
| --- | --- |
| `D=64` | 각 시점의 내부 표현이 64차원 |
| `A=4` | attention head 4개, head당 16차원. 변수 개수 C와 별개 |
| `dim_feedforward=4*D` | 각 시점에 적용하는 FFN이 `64 → 256 → 64` |
| `activation='gelu'` | FFN 두 Linear 사이의 비선형 활성화 |
| `dropout=cfg['dropout']` | 학습 시 dropout 확률 |
| `batch_first=True` | encoder 입출력 순서 `[시퀀스 묶음, 시간, D]` |
| `norm_first=True` | attention과 FFN에 입력하기 전에 LayerNorm 적용 |
| `enable_nested_tensor=False` | 가변 길이/padding 처리에 쓰이는 nested tensor 자동 변환을 끔 |

이 코드의 시퀀스 묶음 크기는 B가 아니라 **B*C**입니다. 각 변수를 별도의 길이 L 시계열로 취급하며 동일한 encoder 가중치를 사용합니다.

```text
관측값 z [B,L,C]
  → 값 embedding + 시간 embedding [B,L,C,D]
  → 변수별 시계열로 재배열 [B*C,L,D]
  → TransformerEncoder: 과거 L개 시점 사이 self-attention
  → memory [B,C,L,D]
  → ChannelInteractionBlock: 관측 시점별 C개 변수 사이 self-attention
  → 과거/미래 시각 query의 cross-attention
  → 공통 feature table Xc [B,L,P], Xq [B,H,P]
  → PFN 또는 MLP (+ 관측값 z [B,L,C])
  → 예측 [B,H,C]
```

블록 하나의 계산은 대략 `u = x + Attention(LayerNorm(x))`, `out = u + FFN(LayerNorm(u))`입니다(dropout 생략). 길이 L과 표현 차원 D는 블록 전후에 유지됩니다. 시간축 attention이므로 이 단계에서 변수 간 attention을 직접 수행하지 않습니다. Encoder에는 이미 관측한 과거 값만 들어가므로 causal mask 없이 전체 과거를 참고합니다. 미래 query에는 시각 정보만 제공하며 미래 정답은 제공하지 않습니다. 이 Transformer는 feature generator의 일부여서 `policy.feature_mode=frozen`이면 함께 고정됩니다.

## Mixed C10/20/40/80/160 MLP 사전학습 → frozen PFN 전환 실험

여기서 10/20/40/80/160은 시계열의 변수 수 **C**입니다. 새 기본 시간 모드에서 앞단이 만드는 공통 feature 수는 `P=14+4*C`로, 각각 **54/94/174/334/654**입니다. ETTh1/2 평가는 원래 변수 7개와 P=42를 사용합니다. 기존 `running_calendar`는 `P=19+4*C`이며 C40=179, C160=659, ETTh는 P=47입니다. 기존 `relative` 모드에서는 `P=9+4*C`, 각각 49/89/169/329/649이며 ETTh는 P=37입니다. 아래 기존 실행 결과는 저장된 시간 모드를 따릅니다.

기존 전체 C160 corpus(`assets/synthetic/timepfn_train`, correlated 15,000개·independent 20,000개 원본 시계열)를 그대로 사용합니다. C별 데이터를 별도로 생성하지 않고 매 episode에서 C개 채널을 무작위로 선택합니다. Context와 target에는 같은 채널 인덱스를 적용합니다. C160 원본의 모든 row/window가 샘플링 대상이며 row cap은 없습니다. 채널 선택을 명시하는 `mixed_channels` profile을 추가했고, 기존 `full40/full160` 실험의 전체 채널 사용 규칙은 유지합니다.

| 단계 | 앞단 | 뒷단 | 학습 데이터/예산 | 평가할 체크포인트 |
| --- | --- | --- | --- | --- |
| MLP 사전학습 | 새로 초기화 후 학습 | MLP `[128,128]` 학습 | C10/20/40/80/160 혼합, 20,000 updates | synthetic validation의 MLP `best.pt`에서 앞단 선택 |
| PFN 교체 직후 | MLP에서 가져온 가중치 | 원본 pretrained LimiX, frozen | optimizer update **0회** | PFN run의 `initial.pt` → ETTh1/2 test |
| 앞단 안정화 | 앞단만 학습 | 같은 PFN 가중치, frozen | 기존 C40 corpus, 200 updates, LR=1e-5 | PFN run의 **`last.pt`(200)** → ETTh1/2 test |

MLP는 batch 16·gradient accumulation 5입니다. 각 optimizer update에서 다섯 C를 한 번씩 섞인 순서로 방문하므로 **C별로 16 episodes, 총 80 episodes/update**입니다. C별 normalized MSE에 동일한 20% 가중치를 줍니다. C160의 원소 수가 많다는 이유로 loss 비중을 늘리지 않습니다. 20,000 updates는 총 160만 episode 추출입니다. 검증은 별도 validation corpus의 고정 window 32개를 각 C에서 평가하며, C별 점수와 동일 가중 평균을 저장합니다. 채널 선택 RNG/순서/cursor도 checkpoint에 저장해 resume 결과를 재현합니다.

앞단 안정화는 batch 1·누적 4·target chunk 2, 200 updates(800 episodes)입니다. 검증은 64개 고정 C40 episodes로 50 updates마다 실행합니다. 초기/최종 test 비교를 위한 추가학습 예산은 미리 고정하며, test 점수는 학습·중단·체크포인트 선택에 입력하지 않습니다. `best.pt`도 별도로 남기지만 기본 파이프라인의 사후 비교는 고정 200 updates의 `last.pt`를 사용합니다. MLP에서 학습한 표현이 PFN에서도 유용한지는 교체 직후와 안정화 후 평가로 확인하는 실험입니다.

설정 파일:

- [synthetic_mixed_mlp.yaml](configs/experiment/synthetic_mixed_mlp.yaml): 앞단/MLP 공동 학습, C 혼합.
- [synthetic_mlp_to_pfn40.yaml](configs/experiment/synthetic_mlp_to_pfn40.yaml): PFN 고정, C40 앞단 학습.
- [mixed.py](src/pfn_ts/synthetic/mixed.py): 채널 혼합 sampler와 고정 paired validation.
- [run_mixed_mlp_pfn.sh](scripts/run_mixed_mlp_pfn.sh): 아래 모든 단계를 순서대로 실행.

2026-10-21 로컬 H200에서 기존 두 학습을 유지한 채 짧은 FP32 메모리 측정을 수행했습니다. GPU 전체 140.4GiB 중 약 57.7GiB가 비어 있었고 이용률은 100%였습니다. MLP batch16·C 혼합 5회 누적은 최대 reserved **5.63GiB**, frozen PFN C40·batch1·chunk2는 **9.33GiB**였습니다. 원본 기록은 [mixed_mlp_pfn_profile_extended.json](artifacts/mixed_mlp_pfn_profile_extended.json)에 있습니다. PFN 측정은 누적 1회이며, 누적 4회는 각 microbatch backward 후 graph를 해제합니다. 현재 GPU 공유 부하에서 단회 시간 측정은 전체 실험 소요시간을 보장하지 않습니다.

실행 스크립트는 [with_gpu_budget.py](scripts/with_gpu_budget.py)로 각 단계의 PyTorch allocator를 **14GiB**로 제한합니다. 실행 전 여유가 budget+8GiB보다 작으면 실행하지 않습니다. CUDA context 등 allocator 외부 메모리는 이 상한에 포함되지 않습니다. 다섯 단계를 동시에 띄우지 않고 순서대로 실행합니다.

새 tmux에서 전체 실행:

```bash
cd /home1/irteam/data-vol1/pfn_ts_lab
tmux new-session -s mixed-mlp-pfn
```

열린 tmux 안에서:

```bash
bash scripts/run_mixed_mlp_pfn.sh all runs/synthetic/mixed_mlp_to_pfn_s0 \
  2>&1 | tee -a artifacts/mixed_mlp_to_pfn_s0.log
```

`Ctrl+b`, `d`로 detach하고 `tmux attach -t mixed-mlp-pfn`으로 다시 접속합니다. 중단 후 같은 `all` 명령을 다시 실행하면 `last.pt`에서 학습을 재개하고 완료된 데이터셋 평가는 건너뜁니다. 같은 실험 root를 동시에 두 번 실행하지 마세요. 새 seed/설정 실험은 다른 root를 사용합니다.

단계별 실행도 가능합니다.

```bash
EXP=runs/synthetic/mixed_mlp_to_pfn_s0
bash scripts/run_mixed_mlp_pfn.sh mlp        "$EXP"
bash scripts/run_mixed_mlp_pfn.sh initialize "$EXP"
bash scripts/run_mixed_mlp_pfn.sh eval-before "$EXP"
bash scripts/run_mixed_mlp_pfn.sh adapt      "$EXP"
bash scripts/run_mixed_mlp_pfn.sh eval-after "$EXP"
```

`initialize`는 MLP의 `best.pt`에서 **features만** 가져와 새 PFN run의 `initial.pt/last.pt/best.pt`를 update 0에 저장합니다. Synthetic 초기 검증은 하지만 optimizer update와 학습 sampling은 하지 않습니다. 이후 `train --resume`이 동일한 초기 상태에서 앞단 학습을 시작합니다. 이 명령은 기존 fine-tuning 중인 PFN run의 가중치를 사용하지 않습니다.

실행되는 주요 명령은 다음과 같습니다. 직접 실행할 때도 GPU budget wrapper를 앞에 붙이는 것을 권장합니다.

```bash
python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_mixed_mlp.yaml \
  --run "$EXP/mlp_mixed" --device cuda:0

python -u scripts/synthetic_experiments.py initialize \
  --config configs/experiment/synthetic_mlp_to_pfn40.yaml \
  --init-from "$EXP/mlp_mixed/best.pt" --load-parts features \
  --run "$EXP/pfn_c40" --device cuda:0

python -u scripts/synthetic_experiments.py evaluate \
  --checkpoint "$EXP/pfn_c40/initial.pt" --datasets ETTh1 ETTh2 \
  --device cuda:0 --split test --allow-test --stride 1 --batch-size 1 \
  --out "$EXP/pfn_c40/manual_eval_before"

python -u scripts/synthetic_experiments.py train \
  --run "$EXP/pfn_c40" --resume "$EXP/pfn_c40/last.pt" --device cuda:0

python -u scripts/synthetic_experiments.py evaluate \
  --checkpoint "$EXP/pfn_c40/last.pt" --datasets ETTh1 ETTh2 \
  --device cuda:0 --split test --allow-test --stride 1 --batch-size 1 \
  --out "$EXP/pfn_c40/manual_eval_after"
```

자동 스크립트의 평가 결과는 `$EXP/pfn_c40/eval_before_ETTh1/ETTh1/B2_test/metrics.json`처럼 저장하며 `before/after`, `ETTh1/ETTh2` 네 조합이 생깁니다. 예측 배열, horizon별/변수별 지표도 같은 폴더에 저장됩니다. ETTh 평가는 L=96/H=96, C=7, 공식 test 구간의 2,785개 시작점과 train-split std 지표를 사용합니다.

## One training run on one or more GPUs

The same `--target-devices` option works with upstream `--length-mode` and
`--length-pairs` sampling. Length/channel ordering, per-microbatch weighting,
scheduler and checkpoint state remain owned by the original runner. See the
[length-mixture GPU instructions](docs/LENGTH_MIXTURE_TRAINING.md)
and [unchanged C40 length recipe with GPU placement](configs/experiment/synthetic_full40_lengths_gpu46.yaml).
The [integrated verification](artifacts/target_parallel_lengths_gpu46_verification_20261028.json)
records exact real-PFN agreement at all five length pairs and a 1.875x speedup
for its explicitly recorded C7/C10 diagnostic mixture. The earlier full160 result
below records the pre-merge fixed-length audit separately.

`--target-devices` accepts one or more devices, with the primary device first.
For example, `cuda:4`, `cuda:4 cuda:6`, and `cuda:4 cuda:6 cuda:7` select one,
two, and three GPUs. One device uses ordinary single-device training, including
trainable-PFN and MLP/plugin policies. Omitting the option keeps the usual
`--device`/`run.device` behavior.

With multiple devices, the existing ordered PFN target chunks are divided among
the primary process and persistent workers. Every GPU sees all input features.
The primary builds the temporal feature graph once; each worker has an identical
frozen PFN. The primary accumulates each worker chunk's loss and common-X
gradients in the original single-GPU order, then backpropagates through the
temporal graph. The optimizer steps after all accumulation microbatches.
Receiver threads drain results while the GPUs compute. Multiple devices require
a frozen LimiX and trainable feature generator; other adaptation policies retain
their ordinary single-device path.

The variable-device implementation passed 499 CPU tests, including exact 1/2/3/4
device execution and N-to-1-to-N resume. Real GPU audits on one GPU (`4`) and
three GPUs (`4,6,7`) passed all four paired updates with exact training-state
agreement. The recorded C7/C10 five-length diagnostic mixture measured a 2.402x
median speedup on three GPUs; this is not a C40 throughput measurement. See the
[variable-device verification](artifacts/target_parallel_variable_devices_verification_20261028.json)
for device counts, chunk assignments, checked state and computational-source hashes.

Batch size, gradient accumulation, target chunk size, data/noise order, loss
normalization, learning rate, clipping, precision and optimizer-step count are
unchanged. Validation, selection, logging and checkpoints remain on the primary
GPU. Only execution placement changes, including on same-run resume. There is no
DDP gradient averaging or automatic batch-size increase. The ordinary single-GPU
configuration remains available.

```bash
# One GPU:
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml \
  --target-devices cuda:4 --run runs/synthetic/full160_gpu4_seed0

# Two GPUs:
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml \
  --target-devices cuda:4 cuda:6 --run runs/synthetic/full160_gpu46_seed0

# Three GPUs:
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml \
  --target-devices cuda:4 cuda:6 cuda:7 --run runs/synthetic/full160_gpu467_seed0

# Resume the same run on three GPUs with its sampler/AdamW/scheduler state:
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --target-devices cuda:4 cuda:6 cuda:7 --run runs/synthetic/full160_gpu46_seed0 \
  --resume runs/synthetic/full160_gpu46_seed0/last.pt
```

Device indices are relative to `CUDA_VISIBLE_DEVICES`. With
`CUDA_VISIBLE_DEVICES=4,6,7`, use `--target-devices cuda:0 cuda:1 cuda:2`. The first target
device is also `run.device`; an explicit conflicting `--device` is rejected.
Multiple GPUs must be distinct and have matching hardware for the tested exact-result
contract. Each worker uses a separate PFN replica and returns ordered FP32
contributions rather than pre-summed partial gradients. Worker failure aborts the
current update; the runner restores its previous completed-update boundary and
closes all workers. GPU count can change on same-run resume. Speed depends on
the workload and transfer overhead; adding N GPUs does not guarantee an N-fold speedup.

Run the actual corpus/PFN comparison before relying on a new hardware or software
combination:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/benchmark_target_parallel.py \
  --devices cuda:4 cuda:6 cuda:7 --warmup 1 --steps 3 \
  --out artifacts/target_parallel_gpu4_gpu6_gpu7.json
```

This performs a warmup pair and at least three measured update pairs, alternating
execution order. Each pair starts from identical model, AdamW and RNG snapshots
and uses the same real corpus episodes and target chunks. It requires exact
`torch.equal` agreement for raw/clipped gradients, updated parameters, optimizer
state and training RNG, plus exact loss and clipping norm. A failed equality or
speed check exits with an error and records the result. Timings include result
transfer, ordered accumulation, backward, clipping and optimizer stepping;
process/model startup is reported separately. The ordinary `profile` command
accepts one device and directs multi-device settings to this paired benchmark.

The 2026-10-28 real-corpus check on GPU 4 and GPU 6 (RTX A6000, PyTorch
2.9.1+cu126, FP32, batch 1, accumulation 1, target chunk 1) passed the warmup and
all three measured pairs with zero-tolerance equality for all checked training
state. Median update time was **121.47 s single GPU / 60.76 s two GPUs**, a
**1.999x** speedup; worker startup took 2.20 s. This measures training updates;
validation remains single-device. The compact [verification record](artifacts/target_parallel_gpu46_verification_20261028.json)
preserves the tested computational-source hashes and all per-pair equality checks.
Use [synthetic_full160_gpu46.yaml](configs/experiment/synthetic_full160_gpu46.yaml)
for the verified placement with every training/data/model setting inherited
unchanged from the ordinary recipe:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160_gpu46.yaml \
  --run runs/synthetic/full160_gpu46_seed0
```

## Verified official source and recipe differences

The inspected official source is pinned to commit `e11d5c2982b0e49b87873cbddcb7712641861268` of [egetaga/TimePFN](https://github.com/egetaga/TimePFN/tree/e11d5c2982b0e49b87873cbddcb7712641861268). The two actual generator files are [LMC_Synth.py](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/synthetic_data_generation/LMC_Synth.py) and [kernel-synth.py](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/synthetic_data_generation/kernel-synth.py). The directory contains no generation shell script. The adapters were compared with [Dataset_GaussianP / Dataset_GaussianPCoregionalization](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/data_provider/data_loader.py) and [data_factory.py](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/data_provider/data_factory.py).

The [paper](https://arxiv.org/html/2502.16294v1) describes 15,000 correlated length-1024, 160-channel MTS, plus independent data roughly 25% of the correlated windows. The checked independent script instead defaults to 20,000 univariate GP rows. The checked pretraining recipe uses correlated crop stride 8 and independent crop stride 1. The independent adapter forms overlapping groups of 160 base rows at group stride 20 and reproduces the upstream default exclusion of the final base row. With L=H=96 these defaults give:

| Family | Source rows | 160-channel trajectories/groups | Windows per trajectory | Available windows |
| --- | ---: | ---: | ---: | ---: |
| Correlated | 15,000 MTS | 15,000 | floor((1024-192)/8)+1 = 105 | 1,575,000 |
| Independent | 20,000 GP rows, 19,999 after explicit exclusion | floor((19,999-160)/20)+1 = 992 | 1024-192+1 = 833 | 826,336 |

The independent/correlated window ratio is about 52.5%, rather than 25%. This implementation chooses the inspected source defaults and records computed inventories; it does not label them an exact reproduction of the paper's full recipe. `data.crop_stride` is a per-family mapping. `independent_first_updates: null` exhausts the independent window pool before the correlated pool in each corpus epoch, matching the source loader order. Setting 0 uses a combined pool; a positive number explicitly chooses an initial independent optimizer-update budget. These choices are checkpointed.

Different model architectures can use exactly the same training corpus. The differences here are separate experimental choices: regenerated realizations instead of the authors' original files, explicitly selected LMC constants, the source-default corpus inventory, and a finite optimizer-update budget. For example, batch1/accumulation4/5,000 updates visits 20,000 of the 2,401,336 available windows; it does not exhaust or cap the stored corpus. Matching data exposure across models requires the same corpus bytes, window selection, augmentation and total episode budget. Architecture changes the computational cost, not the requirement to use different data.

With the full source-default corpus, batch_size=1 and grad_accum_steps=1, the default 50,000-update budget stops inside the 826,336-window independent phase: **zero correlated training windows have been visited at that point**. All correlated windows remain eligible later; the exposure report distinguishes available inventory from actual visits. To visit both families within a short budget, explicitly choose a combined-pool schedule or a shorter independent update phase. For example, the following 10,000-update independent phase is a researcher-selected budget conversion, not a reproduction of upstream full-epoch curriculum:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 \
  --run runs/synthetic/budgeted_curriculum_seed0 --max-updates 50000 \
  --set data.independent_first_updates=10000
```

The official kernel bank, sum/product kernel composition, Weibull latent count clipped to [max(2,C//20),C], uniformly drawn Dirichlet concentration and Dirichlet channel mixing are used through the source functions. Four LMC constants (`dirichlet_min`, `dirichlet_max`, `weibull_shape`, `weibul_scale`) have no upstream argument defaults and were not verified as author values. They must be chosen explicitly. The wrapper adds reproducible row/latent seeds, bounded-memory sequential or ordered process execution and float32 Arrow storage; it records those changes. This uses the TimePFN data prior, not the TimePFN CNN model or a reproduction of all TimePFN training decisions.

The author corpus has **not been acquired in this implementation session**. No unverified public download URL is supplied. Origins remain distinct:

- `author_corpus`: an obtained author artifact with documented recipe/source metadata.
- `official_generator_regenerated`: new seeded realizations from the pinned official generator functions. Author realizations and the missing author recipe constants remain unverified.
- `inspired_pilot`: the older independent local implementation; rejected by this fresh full profile.

Both correlated and independent sources are required. Correlated-only input cannot be called a complete corpus.

As of 2026-10-15, the local `experiment_recipe_parallel_v1` generation has produced and imported both full banks: 15,000 correlated and 20,000 independent training rows, plus 256 correlated and 500 independent validation rows. These are `official_generator_regenerated` data with the experimental constants below. Generated corpora under `assets/synthetic/`, run checkpoints and local transfer snapshots are excluded from Git; a checkout contains the preparation code and recipe, and needs local generation or a separately transferred corpus before training.

## Prepare the source and separate generator environment

The final directories `assets/synthetic/timepfn_train` and `assets/synthetic/timepfn_validation` are created by **import-corpus after generation**, not by `official-generate`. The preparation sequence is four complete Arrow files (train correlated/independent and validation correlated/independent), recipe manifests, two imports, then split/integrity audit.

For the explicitly selected experiment recipe, the wrapper below performs that sequence and stops on the first error. It uses `assets/synthetic/raw/experiment_recipe_v1` so an earlier interrupted file such as `assets/synthetic/raw/train_independent.arrow` is preserved. It refuses existing/incomplete outputs instead of overwriting them.

```bash
cd /home/jongboklee/pfn_ts_lab
export TIMEPFN_DIRICHLET_MIN=0.1
export TIMEPFN_DIRICHLET_MAX=5.0
export TIMEPFN_WEIBULL_SHAPE=1.5
export TIMEPFN_WEIBULL_SCALE=3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
bash scripts/prepare_timepfn_data.sh --check
# Start the full CPU generation/import/audit explicitly, preferably inside tmux:
bash scripts/prepare_timepfn_data.sh
```

`--check` checks dependencies, numerical backend, pinned source, numeric recipe, destinations and CLI configuration without generating trajectories. Full generation uses the separate `timepfn-generator` environment; import/audit use `pfn-ts`. Both environments and the pinned source must already be prepared using the setup below. Use `bash scripts/prepare_timepfn_data.sh --help` for output-path options.

The generator environment pins NumPy 1.26.4. On the local Intel server, the older NumPy 1.23.5 wheel's OpenBLAS 0.3.20 Cooperlake path returned invalid eigenvectors for finite GP covariance matrices. Training row 6 overflowed during float32 conversion even though its latent float64 samples were finite. NumPy 1.26.4 passed the same reproduction. The wrapper now checks a deterministic 128-point RBF eigendecomposition before writing outputs and in each worker, and records NumPy/BLAS details in generation manifests. This preserves the official kernels, seeds and mixing functions; no sample rejection, clipping or missing-value filling is added. Floating-point results can differ between numerical backends, so regenerate both banks with the repaired environment.

For an existing environment and an interrupted `experiment_recipe_v1` run:

```bash
conda run -n timepfn-generator python -m pip install 'numpy==1.26.4'
conda run -n timepfn-generator python -m pip check
bash scripts/prepare_timepfn_data.sh --check --workers 8 \
  --raw-root assets/synthetic/raw/experiment_recipe_v2
bash scripts/prepare_timepfn_data.sh --workers 8 \
  --raw-root assets/synthetic/raw/experiment_recipe_v2
```

Keep the interrupted files for diagnosis; they are not a complete corpus and must not be reused. Changing packages does not repair an already running Python process; start a new generation command after the update.

Generation is CPU NumPy/SciPy GP sampling, so a GPU is not needed for preparation. The wrapper sets bounded BLAS/OpenMP threads and uses unbuffered Python with `conda run --no-capture-output` so progress is visible. Do not treat silence while one GP is sampled as completion. A successful raw file has `.manifest.json` and `.realizations.jsonl` sidecars. An interrupted Arrow without its manifest is incomplete and cannot be imported into the full profile. To retry after interruption, choose a new raw directory with `--raw-root assets/synthetic/raw/experiment_recipe_v2`; retain the partial directory for inspection.

For faster preparation, add `--workers 8` to run eight CPU processes. The default is one. Each worker uses one numerical-library thread; completed rows are written in their original order, with unchanged row seeds, GP kernels and mixing parameters. The task queue is bounded. Worker count is execution metadata, not a change to the training prior. This uses CPU cores rather than eight GPUs.

On 2026-10-14, a small official-source speed diagnostic on this AMD EPYC 9354 host measured correlated 0.62 rows/s sequential versus 4.88 rows/s with eight workers, and independent 2.12 versus 13.57 rows/s (including process startup). The first 16 rows and identity sidecars matched exactly in each family under one numerical thread. The full 15,000/20,000 training and 256/500 validation recipe is therefore estimated at 9–11 hours sequential or about 1.5–2 hours with eight workers, including some import/audit allowance. This is a small-sample extrapolation, not a completed full-corpus timing; machine load and sampled kernels affect runtime. See [speed diagnostic](artifacts/timepfn_generation_speed_20261014_workers8.json).

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
bash scripts/prepare_timepfn_data.sh --check --workers 8 \
  --raw-root assets/synthetic/raw/experiment_recipe_parallel_v1
bash scripts/prepare_timepfn_data.sh --workers 8 \
  --raw-root assets/synthetic/raw/experiment_recipe_parallel_v1
```

If a sequential preparation is already running, let it finish or stop it in its terminal before starting the alternative above. Changing the script or setting environment variables in another terminal does not change the running process. The new raw directory preserves its partial files; interrupted generation is not resumed. Standalone `official-generate` also accepts `--workers N`.

Run from the repository root. Existing LimiX jobs use the `pfn-ts` environment. Keep the generator's pinned dependencies, including the NumPy numerical-backend fix above, in their separate environment:

```bash
conda env create -f environment-timepfn-generator.yml
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-source --out vendor/timepfn_pinned
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py check-config --config configs/experiment/synthetic_full160.yaml
```

The four constants below were explicitly selected for this experiment on 2026-10-14: Dirichlet min0.1/max5.0, Weibull shape1.5/scale3.5. They are researcher choices, not verified author defaults. The official generator functions are still used; generation manifests retain `exact_author_recipe_verified=false`. `export` assigns the values. The `: "${VAR:?message}"` lines only check an already assigned variable and do not assign a value.

The following manual commands are an alternative to the wrapper. Use one workflow; both target the same files. The raw directory is the new `experiment_recipe_v1` subdirectory, preserving earlier interrupted files directly under `assets/synthetic/raw`.

```bash
export TIMEPFN_DIRICHLET_MIN=0.1
export TIMEPFN_DIRICHLET_MAX=5.0
export TIMEPFN_WEIBULL_SHAPE=1.5
export TIMEPFN_WEIBULL_SCALE=3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

: "${TIMEPFN_DIRICHLET_MIN:?Set an explicit positive recipe value}"
: "${TIMEPFN_DIRICHLET_MAX:?Set an explicit value at least the minimum}"
: "${TIMEPFN_WEIBULL_SHAPE:?Set an explicit positive recipe value}"
: "${TIMEPFN_WEIBULL_SCALE:?Set an explicit positive recipe value}"

conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/train_correlated.arrow \
  --family correlated --purpose train --num-series 15000 --channels 160 --length 1024 --max-kernels 5 \
  --seed 310001 --namespace timepfn-train \
  --dirichlet-min "$TIMEPFN_DIRICHLET_MIN" --dirichlet-max "$TIMEPFN_DIRICHLET_MAX" \
  --weibull-shape "$TIMEPFN_WEIBULL_SHAPE" --weibull-scale "$TIMEPFN_WEIBULL_SCALE"
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/train_independent.arrow \
  --family independent --purpose train --num-series 20000 --channels 160 --length 1024 --max-kernels 5 \
  --seed 310002 --namespace timepfn-train
```

Generate a new validation bank with the same prior choices, new seeds and a separate latent/RNG namespace. Its size is an explicit validation recipe, independent of the 32 fixed episodes used for checkpoint selection:

```bash
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/val_correlated.arrow \
  --family correlated --purpose validation --num-series 256 --channels 160 --length 1024 --max-kernels 5 \
  --seed 910101 --namespace timepfn-validation \
  --dirichlet-min "$TIMEPFN_DIRICHLET_MIN" --dirichlet-max "$TIMEPFN_DIRICHLET_MAX" \
  --weibull-shape "$TIMEPFN_WEIBULL_SHAPE" --weibull-scale "$TIMEPFN_WEIBULL_SCALE"
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/val_independent.arrow \
  --family independent --purpose validation --num-series 500 --channels 160 --length 1024 --max-kernels 5 \
  --seed 910102 --namespace timepfn-validation
```

Create recipe manifests explicitly. Generation sidecars additionally contain the exact generator parameters, source hashes and row/latent identities:

```bash
mkdir -p assets/synthetic/raw/experiment_recipe_v1
cat > assets/synthetic/raw/experiment_recipe_v1/train_recipe.json <<'JSON'
{"expected_rows":{"correlated":15000,"independent":20000},"source_revision":"e11d5c2982b0e49b87873cbddcb7712641861268","recipe_choice":"checked source defaults and explicit LMC parameters from generation sidecars; author constants unverified","crop_stride":{"correlated":8,"independent":1},"time_mapping":"synthetic integer sample index maps to elapsed hours at step_hours=1; query horizon does not change scale"}
JSON
cat > assets/synthetic/raw/experiment_recipe_v1/val_recipe.json <<'JSON'
{"expected_rows":{"correlated":256,"independent":500},"source_revision":"e11d5c2982b0e49b87873cbddcb7712641861268","recipe_choice":"separate seeded realizations with training prior parameters; fixed validation corpus","crop_stride":{"correlated":8,"independent":1},"time_mapping":"synthetic integer sample index maps to elapsed hours at step_hours=1; query horizon does not change scale"}
JSON

conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py import-corpus \
  --correlated assets/synthetic/raw/experiment_recipe_v1/train_correlated.arrow \
  --independent assets/synthetic/raw/experiment_recipe_v1/train_independent.arrow \
  --out assets/synthetic/timepfn_train --origin official_generator_regenerated \
  --namespace timepfn-train --purpose train --recipe assets/synthetic/raw/experiment_recipe_v1/train_recipe.json --time-step-hours 1
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py import-corpus \
  --correlated assets/synthetic/raw/experiment_recipe_v1/val_correlated.arrow \
  --independent assets/synthetic/raw/experiment_recipe_v1/val_independent.arrow \
  --out assets/synthetic/timepfn_validation --origin official_generator_regenerated \
  --namespace timepfn-validation --purpose validation --recipe assets/synthetic/raw/experiment_recipe_v1/val_recipe.json --time-step-hours 1
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py corpus-audit \
  --train assets/synthetic/timepfn_train --val assets/synthetic/timepfn_validation --lookback 96 --horizon 96
```

The training environment needs PyArrow for Arrow import (`conda run -n pfn-ts python -m pip install 'pyarrow>=18,<25'`, also available through the `synthetic-full` extra), without applying upstream requirements to it. Import streams bounded record batches into mmap shards; it never materializes the whole Arrow as pandas/list/np.stack. No max_series or max_channels limit exists. Manifests record original and used rows, source/checkpoint hashes, layout, explicit last-row exclusion, family, realization/latent identities, namespace/seeds and transformations. Nonfinite trajectories are rejected: the upstream full-trajectory NaN filling would use future values, so it is not silently applied here.

If independent generation is impossible, explicit `corpus-holdout` splits original correlated rows and independent base GP rows before grouping. It records `full_original_training_corpus_preserved: false`; it is not the default protocol:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py corpus-holdout \
  --bank assets/synthetic/timepfn_train \
  --train-out assets/synthetic/timepfn_holdout_train --val-out assets/synthetic/timepfn_holdout_validation \
  --val-fraction 0.1 --seed 910002
```

## Profile, train, resume and evaluate

Prepare the official LimiX-16M checkpoint and the experiment's code revision from the repository root. After reviewing the [model license](https://huggingface.co/stable-ai/LimiX-16M/blob/main/LICENSE.txt), run:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/bootstrap_limix.py \
  --device cuda:0 --accept-limix-license \
  --revision 9d78c1b420b29a75d9e0149b08399927c1be2457
```

The bootstrap downloads the checkpoint, verifies its fixed SHA256, and requires strict weight loading plus an input-gradient probe. Successful installation writes `assets/checkpoints/limix16m/LimiX-16M.ckpt`, `assets/checkpoints/limix16m/manifest.json` and `vendor/limix`; the default synthetic configuration reads that manifest. This is separate from CPU data generation. When `CUDA_VISIBLE_DEVICES=0` selects the intended physical GPU, use `cuda:0` inside the process.

First profile the actual raw LimiX at L=H=96, C=160, P=654 in the new default time mode (P=659 with `running_calendar`, P=649 with `relative`). Choose a free device explicitly. The profile writes one-update time, peak GPU memory, target coverage 160/160, X gradients, module gradients and frozen state hashes. A missing GPU or feature-cap failure is reported as not run/blocked or an error; debug_ridge does not certify LimiX. The diagnostic input fixture is random full160 context/targets, not a generated full corpus or a training result. The inspected legacy native LimiX label-mask implementation confuses the target-task batch axis with the time axis for overly large chunks; this path explicitly rejects chunk sizes above L=96. The default chunk size 1 respects that constraint and keeps every target.

Both the training target-chunk path and `backbone.task_chunk_size` used by ordinary validation/evaluation are guarded. "FP32" means FP32 parameters, feature-generator computation and no AMP: the inspected native LimiX label encoder contains an explicit float16 intermediate, which is separately disclosed in numerical evidence rather than described as entirely FP32 arithmetic.

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py profile \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 --out artifacts/synthetic_full160_profile.json
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 \
  --run runs/synthetic/full160_seed0 --max-updates 50000
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 \
  --run runs/synthetic/full160_seed0 --resume runs/synthetic/full160_seed0/last.pt --max-updates 75000
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py validate \
  --checkpoint runs/synthetic/full160_seed0/best.pt --device cuda:4 --out artifacts/synthetic_validation.json
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py evaluate \
  --checkpoint runs/synthetic/full160_seed0/best.pt --datasets ETTh1 ETTh2 \
  --variants B2 \
  --data-root assets/data --split test --allow-test --stride 1 --device cuda:4 \
  --out runs/synthetic/eval/full160_seed0
```

To evaluate the final optimization state separately, use the same `evaluate` command with `last.pt` and a separate output directory. B1 is always this fresh run's step-0 `initial.pt`; another run's initial checkpoint or a legacy ETTh B1 is refused. B2 uses the exact stored feature-generator state. No module/head reinitialization or parameter update takes place during ETTh prediction. Each dataset uses its original 7 channels and every valid stride-1 test origin. Model normalization uses observed context only. ETTh train std is passed only to metric computation, and future truth reaches only metric/loss calculation. Test evaluation requires `--allow-test` and never occurs inside training.

Evaluation writes `metrics.json`, `predictions.npz`, `origins.csv`, `per_horizon.csv`, `per_variable.csv` per dataset/variant, plus `evaluation_protocol.json`, with checkpoint identity and training/selection exposure. Shape compatibility for C=160,7,1,16 is distinct from any measured 160-to-7 performance generalization.

For the same fine-tuned PFN with 512 observed rows and the existing 96-step horizon:

```bash
python -u scripts/synthetic_experiments.py evaluate \
  --checkpoint runs/synthetic/full40_pfn_only/best.pt --datasets ETTh1 ETTh2 \
  --context-length 512 --batch-size 4 --task-chunk-size 28 \
  --variants B2 --data-root assets/data --split test --allow-test --stride 1 --device cuda:0 \
  --out runs/synthetic/full40_pfn_only/eval_L512_H96
```

`--context-length` (alias `--lookback`) changes only the observed evaluation window; its default is the saved training lookback. Model weights, training config, saved time-feature schema and 96-step horizon stay unchanged. In `continuous_calendar14`, running coordinates are recomputed over the requested context+query window; calendar phases remain tied to their actual timestamps. Legacy modes retain their original scale. With the standard ETTh splits, L96 and L512 use the same test origins and train-fitted metric scaling; context-local input normalization uses the requested window. `--task-chunk-size` overrides PFN task batching only during evaluation and otherwise defaults to the checkpoint setting. Larger batches/chunks use more GPU memory. Metrics and `evaluation_protocol.json` record training/evaluation lengths and the effective batch/chunk settings. A longer window requires a backend that supports variable context lengths, as the PFN does; the fixed-input MLP does not.

### Continue the completed C40 run with cosine decay

The completed C40 experiment can reuse its corpus, model, AdamW moments, sampler position and RNG state for another 40,000 updates. Run the following from the repository root with the `pfn-ts` environment active. Select a GPU visible in the current environment with `CUDA_VISIBLE_DEVICES` (check `nvidia-smi -L`); its index may differ from the host `/dev/nvidia*` filename, and the selected GPU is `cuda:0` inside the process. The examples below use the current environment's sole visible GPU, index 0.

```bash
conda activate pfn-ts
RUN=runs/synthetic/full40_lr0.0001_a4_k16_u40000_s0
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python -u scripts/synthetic_experiments.py train \
  --run "$RUN" --resume "$RUN/last.pt" \
  --max-updates 80000 --device cuda:0 \
  --start-cosine-decay --cosine-min-lr 0.00001
```

Omitting `--config` during resume loads the complete saved configuration, including C40, p4, batch size 1, accumulation 4, target chunk size 16, the existing validation protocol and disabled early stopping. `--max-updates 80000` means 80,000 total updates, not 80,000 additional updates. The run directory keeps its original `u40000` name. On the completed 40,000-update checkpoint, this starts at the saved `training.lr=0.0001`, with `start_update=40000`, `end_update=80000` and `min_lr=0.00001`. The first additional optimizer update uses 0.0001. The scheduler computes the next update's LR after each successful optimizer update, reaching 0.00001 after update 80,000. No new corpus generation is needed.

`--start-cosine-decay` explicitly permits a one-time change from `scheduler.name: none` to `cosine`. Only this transition also permits changing the starting LR with `--set training.lr=...`; architecture, data, seed, optimizer settings and selection protocol remain subject to the ordinary resume checks. Applying the transition flag to an already-cosine checkpoint is rejected. Before changing the run, the transition saves the previous `last.pt`, `best.pt` when present, `config.json`, `protocol.json` and `training_summary.json` when present under `schedule_transitions/update_0040000/`. The original `initial.pt` stays in place. Best-model selection continues across the entire run, so the existing `best.pt` remains selected until a later synthetic validation strictly improves on it.

If the cosine continuation is interrupted, resume with the saved configuration and schedule, omitting both transition flags:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python -u scripts/synthetic_experiments.py train \
  --run "$RUN" --resume "$RUN/last.pt" \
  --max-updates 80000 --device cuda:0
```

The persisted `start_update` and `end_update` are independent of later `max_updates` extensions. Extending this cosine run past update 80,000 keeps LR at `min_lr`; it does not stretch or restart the decay. `history.csv` records `lr` used for the completed update and `next_lr` prepared for the next update. Historical rows from older checkpoints leave these newly added columns blank.

For a new run, the equivalent scheduler configuration is explicit:

```yaml
training:
  lr: 0.0001
  scheduler:
    name: cosine
    start_update: 0
    end_update: 80000
    min_lr: 0.00001
```

Schedule computation and saved state live in [schedules.py](src/pfn_ts/synthetic/schedules.py), configuration validation in [config.py](src/pfn_ts/synthetic/config.py), CLI parsing and saved-config loading in [cli.py](src/pfn_ts/synthetic/cli.py), and resume guards, transition snapshots and optimizer integration in [runner.py](src/pfn_ts/synthetic/runner.py). The commands above are instructions for launching training; updating the code or documentation does not launch a run.

## Paired synthetic channel diagnostic during training

`diagnose-channels` is a separate evaluation process. It does not change training
data, the 40-target training loss, the trainer's validation/selection settings, or
any source checkpoint. It first copies the supplied checkpoints and fixed
validation manifest into its own output directory, so replacement of the live
`last.pt` or `best.pt` cannot change the model being evaluated.

The diagnostic uses the existing held-out synthetic validation episodes. For each
episode it fixes seven channel IDs using `--channel-seed`, then slices the already
noised 40-channel batch. The time window, timestamps, selected targets, and their
context/noise values are therefore identical in the paired comparison.

| Condition | Input channels | Scored targets |
| --- | --- | --- |
| Syn-Val-40 | All 40 | All 40 |
| Full-40-same-7 | All 40 | The fixed seven |
| Syn-Val-7 | The fixed seven | The same seven |

Compare **Full-40-same-7 against Syn-Val-7** to hold the target identities constant.
Syn-Val-40 retains the original all-target reference. Results report both
context-normalized MSE and MAE, overall and separately for `independent` and
`correlated` episodes. The difference combines information removal with input
width changes; it does not by itself establish an architectural defect.

For the current run, compare its own random `initial.pt`, its archived 40,000-update
state, and a snapshot of the latest continuation state:

```bash
conda activate pfn-ts
RUN=runs/synthetic/full40_lr0.0001_a4_k16_u40000_s0
OUT=artifacts/synthetic_channels_check01

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python -u scripts/synthetic_experiments.py diagnose-channels \
  --checkpoints \
    "$RUN/initial.pt" \
    "$RUN/schedule_transitions/update_0040000/last.pt" \
    "$RUN/last.pt" \
  --out "$OUT" \
  --device cuda:0 \
  --subset-channels 7 \
  --channel-seed 910007 \
  --task-chunk-size 1 \
  --cuda-memory-fraction 0.10
```

Without `--max-episodes`, all original fixed validation episodes are used (256 in
this run). For a short functionality/memory check use a different output directory
and add `--max-episodes 8`. The subset retains both synthetic families. Channel
IDs for an original episode remain the same across the short and full checks.
Use a new `--out` for each later checkpoint comparison and keep `--channel-seed`
unchanged. A single early comparison cannot establish a plateau; repeated
measurements at later updates are needed.

The process uses evaluation mode, no gradients, batch size one and target task
chunk size one. The CUDA memory fraction limits this evaluation process's PyTorch
allocator, not the training process or all CUDA allocations. Check available
memory before launching; concurrent evaluation shares GPU compute and can slow
training. A local two-episode probe while training was active used about 0.42 GiB
of peak PyTorch reserved memory, with roughly 67 GiB free before the probe.
A subsequent three-checkpoint/eight-episode integration check was observed at
about 1.4 GiB of total process GPU memory, including the CUDA context.

`summary.csv` contains condition/family scores, `per_episode.csv` contains paired
episode scores, and `report.json` records checkpoint steps, hashes, settings and
comparisons against the supplied initial checkpoint. Checkpoint copies and the
fixed channel/task manifest remain under the diagnostic output directory.

The trainer itself continues to replace `last.pt` every 50 updates in this run
and replace `best.pt` only when its original synthetic validation improves.
`initial.pt` remains unchanged; `schedule_transitions/update_0040000/` preserves
the pre-cosine checkpoints. Evaluation snapshots do not turn on periodic
checkpoint archival for training.

## Fixed validation and protocol guards

Training defaults to independent synthetic validation with immutable episode/crop/noise manifest (32 episodes, seed 910001). Multiplicative N(1,0.1) noise is drawn separately for context and targets; validation noise seeds are fixed, while training noise follows checkpointed sampler RNG. Train/val share no source row, GP realization or latent realization. Overlapping independent channel groups are formed only after the base banks are separated. Within each trajectory a crop contains [96 observed | 96 future]; trajectories are never concatenated. The new `continuous_calendar14` mode normalizes two running coordinates to [-1,1] over each context+query crop and preserves twelve calendar sin/cos values from timestamps anchored at `data.calendar_start`. Legacy `running_calendar` retains series-global raw indices, elapsed hours and nineteen calendar/index features; the original `relative` mode retains scale_hours=96 irrespective of query horizon.

Family metrics and overall loss are separate; the fixed mixture uses available-window proportions with at least one episode per family. Overall weighting is uniform over equal-size episodes/horizons/targets and does not vary with curriculum. Validation restores training mode and Python/NumPy/Torch CPU/CUDA RNG and does not advance training sampler state. Better synthetic validation measures generalization under that synthetic prior; it does not guarantee better ETTh performance.

Modes are `synthetic`, `real`, `both`, `none`. In `both`, `selection_source` chooses one metric and they are not implicitly averaged. Real validation is a target-informed protocol with explicit opt-out, for example:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --run runs/synthetic/target_informed_seed0 \
  --validation-mode both --selection-source real --allow-real-validation \
  --set 'validation.real_datasets=[ETTh1,ETTh2]' --max-updates 50000 --device cuda:4
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --run runs/synthetic/no_selection_seed0 \
  --validation-mode none --selection-source none --device cuda:4
```

`none` creates last/initial states but no validation-best `best.pt`, and requires disabled early stopping. Strict mode cannot open any real validation CSV or use real statistics for training/selection. `--selection-source real` explicitly records `validation.metric=target_train_standardized_mse`; synthetic selection requires `context_normalized_mse`. Direct YAML/--set changes must also specify the matching metric. Real gradient, selection and monitoring exposure are separate checkpoint provenance fields. Strict describes this run's gradient and selection protocol; earlier architecture/hyperparameter exploration using ETT and unaudited raw PFN pretraining data remain disclosed.

Synthetic checkpoints retain format_version=3 and `fresh_suite=pfn-ts-synthetic-fresh-full160-v1` for compatibility. They atomically save module state/config, backend identity/digest, optimizer/update state, RNG, sampler/curriculum cursor, fixed validation/corpus identities, selection/best phase and step, patience count, runtime/coverage. Fine-tuned PFNs and all MLP/plugin backends additionally store `backbone_state`; original frozen-PFN checkpoints without it remain readable. Explicit initialization records source path/hash, selected parts and ancestry. Opt-out real validation additionally fingerprints the CSV, benchmark train statistics and selected origins and verifies them during validation and resume. An interrupted partial optimizer update rolls feature/backend weights, optimizer, sampler and RNG back to the last completed update. Ordinary same-run resume can extend max_updates and change execution device; the explicit `--start-cosine-decay` transition additionally permits a constant-to-cosine schedule and an optional starting-LR change. Changing data identity, C, seed, selection protocol or architecture requires a new run with `--init-from`. Legacy checkpoints retain their provenance; their original loaders remain available. Training never reads test result files.

To change task batching in an existing frozen native LimiX run, use the explicit
resume-only `--retune-task-chunks` option (frontend `module.dropout` must be zero):

```bash
python -m pfn_ts.synthetic.cli train --run "$RUN" --resume "$RUN/last.pt" \
  --retune-task-chunks --target-chunk-size 4 --set backbone.task_chunk_size=4
```

Choose chunk sizes by profiling the actual channel count and available GPU memory;
the example is not a memory or speed guarantee. Training uses `target_chunk_size`,
while validation uses `backbone.task_chunk_size`. At least one must change, and
both must be positive integers no larger than the lookback. Before continuing,
the trainer archives the prior last/best checkpoints and configuration under
`execution_transitions/update_<update>/` and records the old/new sizes in provenance.
Further retunes before the next completed update use `_02`, `_03`, etc. suffixes,
so reducing chunks after a failed update preserves every prior snapshot.
Optimizer, scheduler, sampler, RNG, update count and selection history are retained;
`initial.pt` is unchanged. All targets and loss weighting remain the same, although
FP32 rounding can change. Other protocol changes remain prohibited. Omit
`--retune-task-chunks` on later resumes once the new sizes are saved.

## Migration and validation evidence

`src/pfn_ts/synthetic/` is the only canonical synthetic package; the former separate `synthetic_fresh` package has been removed. Use `scripts/synthetic_experiments.py train --config configs/experiment/synthetic_full160.yaml --run ...` for random new modules plus the raw PFN manifest, both uncapped official source families at all 160 channels, and independent synthetic selection.

Existing real-parent continuation checkpoints retain their format and protocol. Their loaders live in `src/pfn_ts/synthetic/legacy/`, and their commands now use `scripts/synthetic_continuation.py train --init-from <real best.pt> --mode mixed|synthetic|real ...`. See [SYNTHETIC_CONTINUATION.md](docs/SYNTHETIC_CONTINUATION.md) for generation, training, resume and evaluation commands. This compatibility path may use seven selected channels and corpus caps; it remains a real-ancestor continuation.

New corpus and run defaults are `assets/synthetic/timepfn_train`, `assets/synthetic/timepfn_validation` and `runs/synthetic/full160_seed0`. Existing data/run/checkpoint artifacts are not moved or rewritten. The previous pilot bank uses its own bank names under `assets/synthetic/`. Stored `fresh_suite` identifiers remain unchanged for checkpoint compatibility.

CPU verification can be run independently of any official corpus or GPU:

```bash
conda run -n pfn-ts python -m pytest tests/test_fresh_corpus.py tests/test_fresh_optimization.py tests/test_fresh_runner.py tests/test_fresh_cli_eval.py -q
conda run -n pfn-ts python -m pytest tests/test_synthetic_extension.py tests/test_ett_extension.py -q
```

CPU debug fixtures are reduced-row, explicitly labeled smoke corpora and retain 160 channels. They verify initialization, leakage boundaries, exact gradients, frozen-state invariance, checkpoint/sampler/RNG behavior, scripted selection curves and ETTh evaluation output. They do not constitute official corpus generation or a GPU training success. The implementation session's exact executed checks and any real LimiX GPU evidence are reported separately in the final implementation report; no peak-memory or throughput value is invented here.
