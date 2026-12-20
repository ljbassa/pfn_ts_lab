# C40 앞단 attention ablation

모든 설정은 기존 `timepfn40_train`/`timepfn40_validation` corpus를 사용한다.
PFN은 pretrained LimiX로 고정하고 앞단만 처음부터 학습한다.

| 실험 | 설정 파일 (`configs/experiment/` 아래) | 시간축 처리 | 앞단 채널 attention |
| --- | --- | --- | --- |
| 비교 기준 | `synthetic_full40_attention_baseline.yaml` | temporal self-attention + time-query cross-attention | 사용 |
| 1. History + convolution | `synthetic_full40_history_conv_shared.yaml` | history에서 추정한 추세·주기·위상 + local convolution | 사용 |
| 2. Feature attention 제거 | `synthetic_full40_no_feature_attention.yaml` | 비교 기준과 동일 | 제거 |
| 두 변경 결합 | `synthetic_full40_history_conv_no_feature_attention.yaml` | history + convolution | 제거 |

여기서 feature attention은 앞단 `ChannelInteractionBlock`의 채널 간 attention을 뜻한다.
실험 2에서는 이 블록 전체(attention, FFN, LayerNorm, residual 처리)를 Identity로 교체한다.
PFN 내부 feature attention은 그대로 둔다. 실험 1에서는 temporal self-attention과
time-query cross-attention을 **모두** 제거하고, 채널 attention은 유지해 시간축 처리의
변경을 분리한다. 결합 설정에는 앞단 attention이 전혀 없다.

## History + convolution이 만드는 특징

입력은 context에서만 정규화한 관측값과 context/query timestamp다. 미래 정답은 받지 않는다.

1. 채널별 관측 history에서 선형 추세를 제거한 후 FFT power가 큰 주파수 3개를 선택한다.
2. 선택한 주파수의 sin/cos와 선형 추세를 ridge regression으로 함께 재적합한다.
   위상 기준은 마지막 관측 시점이며 `a*sin(ωt)+b*cos(ωt)`의 위상은 `atan2(b,a)`다.
3. 각 context/query timestamp에서 추세, seasonal/quadrature 성분, history 길이로
   정규화한 주기를 평가한다. quadrature는 `a*cos(ωt)-b*sin(ωt)`로 진폭과 위상을 보존한다.
4. 관측값에는 채널 간 파라미터를 공유하는 kernel 3/7/15 depthwise convolution과
   pointwise mixing을 적용한다. 채널 attention을 켠 경우 이 관측 memory에 한 번 적용한다.
5. 실험 1의 `shared_last_mean` 설정은 채널별 마지막 관측 특징 64개와 전체 관측 특징의
   시간 평균 64개를 연결한다. 이 128차원 벡터를 관측·미래 시점 모두에서 동일하게 사용한다.
   각 시점의 추세·주기·위상 및 시간 특징을 붙여 공유 MLP로 채널당 4개 특징을 만든다.
   이전 실험 1과 결합 실험의 `per_time` 방식은 관측 시점별 local 특징과 미래의 마지막
   관측 특징을 사용한다. 이전 실험 1은 `synthetic_full40_history_conv.yaml`로 재현할 수 있다.

Convolution은 이미 관측된 history 안에서 양방향이며, 미래 값을 입력으로 만들지 않는다.
Decoder는 시점별로 독립적이어서 horizon을 늘리거나 query 순서를 바꿔도 동일 시점의
특징은 같다. 파라미터 수는 C/L/H에 의존하지 않는다.

이 구현의 주기 추정은 **관측 길이의 Fourier grid**에 제한된다. 관측 구간보다 긴 주기는
신뢰성 있게 추정하지 못하며, off-grid 주파수는 근사한다. 등간격·증가 timestamp와
최소 4개 관측값을 요구하고, 잘못된 간격은 오류로 처리한다. 공통 시간 특징
`psi(t)`의 고정 주기 6/24/168/720시간은 비교군과 동일하게 유지하며, history에서 추정한
주기와는 별개다. 새 경로의 설정은 `module.history_top_k`, `module.history_ridge`,
`module.conv_kernel_sizes`로 바꿀 수 있다.

## 공통 비교 조건

- C40, L=96, H=96, 입력 특징 수 `9 + 40*4 = 169`
- Frozen LimiX, FP32, batch 1, accumulation 4, AdamW LR `1e-4`
- 40,000 optimizer updates, target chunk 4, seed 0
- 같은 synthetic validation 256개, seed 910001, 250 updates마다 검증
- `context_normalized_mse` 최소인 `best.pt` 선택, `last.pt`는 10 updates마다 저장

기존 20시간 channel launcher 설정과 달리 이 비교 설정은 **같은 update 수**를 사용한다.
구조 변경에 따라 앞단 파라미터 수와 소요 시간은 달라진다. 필요하면 seed 0/1/2로 반복하고,
성능과 실행 시간을 따로 비교한다. 과거 run은 데이터/검증 episode/학습량이 같을 때만
직접 비교하며, 기본 비교군은 위 baseline 설정으로 새로 학습한다.

## 실행

저장소 루트에서 `conda activate pfn-ts`를 실행한다. 아래 네 명령은 각각 별도 실험이다.
원하는 명령을 하나씩 실행하거나, 서로 다른 GPU를 명시해 실행한다.
각 `--run`은 새 경로여야 하며, GPU 번호는 사용 가능한 장치에 맞춘다.

```bash
# 비교 기준
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_attention_baseline.yaml \
  --run runs/synthetic/c40_attention_baseline_s0 --device cuda:0

# 실험 1: temporal attention 없는 history + convolution
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_history_conv_shared.yaml \
  --run runs/synthetic/c40_history_conv_shared_s0 --device cuda:0

# 실험 2: 앞단 feature attention 제거
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_no_feature_attention.yaml \
  --run runs/synthetic/c40_no_feature_attention_s0 --device cuda:0

# 두 변경 결합
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_history_conv_no_feature_attention.yaml \
  --run runs/synthetic/c40_history_conv_no_feature_attention_s0 --device cuda:0
```

`--target-devices cuda:0 cuda:1`로 기존 frozen-PFN target 병렬화도 사용할 수 있다.
기존 설정을 직접 바꾸려면 `--set module.frontend=history_conv`와
`--set module.channel_attention=false`를 독립적으로 지정한다.
Seed 반복에는 `--set run.seed=1`과 다른 `--run` 경로를 지정한다.

새 구조는 새로운 실험으로 시작한다. 기존 attention checkpoint를 다른 구조에 그대로
`--resume`하거나 feature weights를 그대로 가져오는 것은 거부된다. 같은 실험의 재개는:

```bash
python scripts/synthetic_experiments.py train \
  --run runs/synthetic/c40_history_conv_shared_s0 \
  --resume runs/synthetic/c40_history_conv_shared_s0/last.pt
```

실제 corpus로 짧은 동작 확인을 하려면 새 run에서 아래처럼 실행한다.
이 결과는 본학습의 정확도 비교용이 아니다.

```bash
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_history_conv_shared.yaml \
  --run runs/synthetic/c40_history_conv_shared_smoke_s0 --device cuda:0 \
  --max-updates 1 --grad-accum-steps 1 --val-every 1 \
  --save-last-every 1 --set validation.num_episodes=2
```

## 평가

우선 동일한 synthetic validation의 `best.pt` MSE를 비교한다. 아래 명령은 저장된
동일 검증 episode를 다시 평가한다.

```bash
python scripts/synthetic_experiments.py validate \
  --checkpoint runs/synthetic/c40_history_conv_shared_s0/best.pt \
  --device cuda:0 --out artifacts/c40_history_conv_shared_s0_validation.json
```

ETTh로의 전이 성능도 비교하려면 모든 run에 같은 split, L/H, stride를 사용한다.
다음은 ETTh1/ETTh2 validation 예시다. `B1`은 각 run의 초기 앞단,
`B2`는 선택된 학습 앞단이므로 앞단 학습 전후도 함께 확인할 수 있다.

```bash
python scripts/synthetic_experiments.py evaluate \
  --checkpoint runs/synthetic/c40_history_conv_shared_s0/best.pt \
  --datasets ETTh1 ETTh2 --split val --variants B1 B2 \
  --context-length 96 --prediction-length 96 --stride 1 \
  --device cuda:0 --out runs/ett_eval/c40_history_conv_shared_s0_val
```

실험 2의 목표인 “비슷한 성능”은 baseline 대비 MSE 차이/비율과 여러 seed의 변동으로
판단한다. 실험 1도 baseline 대비 실제 검증·전이 성능을 확인해야 하며, 구현 및 smoke
test만으로 성능 향상을 주장하지 않는다.
