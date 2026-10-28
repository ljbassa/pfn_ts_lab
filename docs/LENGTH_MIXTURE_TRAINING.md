# Context / prediction length mixtures

`L-H`는 관측 context L개에서 미래 H개를 예측한다는 뜻입니다.
기본 학습은 기존 96-96을 유지합니다. `train`, `initialize`, `check-config`,
`profile`에 다음 인자를 사용할 수 있습니다.

| 인자 | 학습 조합 |
| --- | --- |
| `--length-mode fixed` (기본값) | 기존 `data.lookback`, `data.horizon` |
| `--length-mode short` | 96-96, 96-192, 96-336 |
| `--length-mode long` | 256-96, 672-192 |
| `--length-mode both` | 위 다섯 조합 |
| `--length-pairs 96-96 256-96 672-192` | 지정한 조합 (`custom` 자동 선택) |

각 microbatch는 하나의 L/H 조합만 사용합니다. 모든 조합을 한 번씩 섞어
순회하고 다음 순회에서 다시 섞으므로 길이가 긴 target이 loss를 지배하지
않습니다. 각 microbatch의 context-normalized MSE를 평균하여 학습합니다.
`--grad-accum-steps`는 자유롭게 지정할 수 있습니다. 조합 개수의 배수로 설정하면
각 optimizer update에도 모든 길이가 균등하게 포함됩니다. 기존 채널 혼합과도
함께 사용할 수 있으며 채널 혼합의 accumulation 배수 조건은 유지됩니다.
길이와 채널을 동시에 섞을 때는 각 길이에서 채널 순회를 별도로 진행합니다.
매 optimizer update에 모든 길이×채널 조합을 포함하려면 accumulation을
`길이 조합 수 × 채널 조합 수`의 배수로 설정합니다.

기존 길이 1024 corpus로 모든 기본 조합을 학습할 수 있습니다.
최대 필요한 길이는 672+192=864입니다. Custom 조합의 L+H가 corpus보다 길면
학습 시작 전에 오류로 알려줍니다. 데이터에 padding이나 이어붙이기를 하지 않습니다.

## 실행

저장소 루트에서 `pfn-ts` 환경을 사용합니다. C40 preset은 기존
`assets/synthetic/timepfn40_train`, `timepfn40_validation`을 사용합니다.
LimiX task/target chunk는 긴 context의 메모리 사용을 고려해 1로 설정했습니다.

```bash
# 짧은 context + 더 긴 미래 예측
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths_short.yaml \
  --run runs/synthetic/lengths_short --max-updates 1000

# 긴 context
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths_long.yaml \
  --run runs/synthetic/lengths_long --max-updates 1000

# 두 그룹 모두
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths.yaml \
  --run runs/synthetic/lengths_both --max-updates 1000

# 기존 config에서도 인자로 선택할 수 있습니다 (C160 config에도 동일).
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40.yaml \
  --length-mode both --grad-accum-steps 5 \
  --target-chunk-size 1 --set backbone.task_chunk_size=1 \
  --run runs/synthetic/lengths_args --max-updates 1000

# 직접 지정
python scripts/synthetic_experiments.py check-config \
  --config configs/experiment/synthetic_full40.yaml \
  --length-pairs 96-96 256-96 672-192
```

## GPU 개수를 선택하는 길이 혼합 학습

기존 길이 설정에 `--target-devices`로 사용할 GPU를 나열합니다.
`cuda:4`는 한 장, `cuda:4 cuda:6`은 두 장,
`cuda:4 cuda:6 cuda:7`은 세 장을 사용합니다. 첫 장치가 primary입니다.
각 microbatch의 L/H, 채널 선택, noise와 sampler 순서, accumulation, scheduler,
optimizer 업데이트 횟수는 단일 GPU 실행과 같습니다. 각 GPU가 기존 target
chunk를 나눠 계산하고, primary GPU는 원래 chunk 순서로 loss와 gradient를
누적합니다. 길이마다 feature graph는 한 번 만들며 validation과 checkpoint는
primary GPU에서 처리합니다. 여러 GPU는 frozen LimiX와 trainable feature
generator 조합을 지원합니다. 한 장만 지정하면 trainable PFN 및 MLP/plugin을
포함한 기존 단일 GPU 경로로 실행됩니다. 옵션을 생략하면 기존 `--device`와
`run.device`를 사용합니다. 여러 장치는 서로 다른 GPU여야 하고 하드웨어가
같아야 합니다. GPU 개수에 비례하는 속도 향상은 보장하지 않으며 실제 설정으로
측정해야 합니다.

가변 GPU 구현은 CPU 장치 수 1·2·3·4개와 N→1→N 재개를 포함한 전체 테스트
499개를 통과했습니다. 실제 GPU 한 장(4)과 세 장(4·6·7)에서도 다섯 길이
조합의 학습 상태가 단일 GPU와 정확히 일치했습니다. C7·C10 검증 설정에서
세 장의 측정 중앙값은 약 2.40배 빨랐습니다. 설정과 결과는
[가변 장치 검증 기록](../artifacts/target_parallel_variable_devices_verification_20261028.json)에
보관했습니다.

```bash
# GPU 한 장
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths.yaml \
  --target-devices cuda:4 \
  --run runs/synthetic/lengths_both_gpu4 --max-updates 1000

# GPU 두 장
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths.yaml \
  --target-devices cuda:4 cuda:6 \
  --run runs/synthetic/lengths_both_gpu46 --max-updates 1000

# GPU 세 장
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths.yaml \
  --target-devices cuda:4 cuda:6 cuda:7 \
  --run runs/synthetic/lengths_both_gpu467 --max-updates 1000

# 동일 설정을 상속하는 GPU 4·6 preset
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths_gpu46.yaml \
  --run runs/synthetic/lengths_both_gpu46 --max-updates 1000

# 기존 길이 분포·sampler·AdamW·scheduler 상태를 유지하며 GPU 개수를 바꿔 재개
python scripts/synthetic_experiments.py train \
  --run runs/synthetic/lengths_both_gpu46 \
  --resume runs/synthetic/lengths_both_gpu46/last.pt \
  --target-devices cuda:4 cuda:6 cuda:7 --max-updates 2000
```

GPU 번호는 `CUDA_VISIBLE_DEVICES`에 상대적입니다. 환경변수가 `4,6,7`이면
`--target-devices cuda:0 cuda:1 cuda:2`로 지정합니다. 길이 분포를 변경하는 경우는
아래의 기존 `--init-from` 규칙을 그대로 따릅니다. 장치 배치만 바꾸는 것은
같은 run에서 `--resume`으로 가능합니다.

2026-10-28 통합 검증에서는 실제 C160 corpus의 명시적 C7·C10 채널 혼합을
사용해 다섯 L/H를 각 채널 수에서 모두 실행했습니다. 워밍업과 연속 3회 측정의
loss, raw/clipped gradient, 가중치, AdamW, scheduler, RNG가 단일 GPU와
오차 허용 없이 일치했습니다. 측정 중앙값은 단일 GPU 10.44초, GPU 4·6은
5.57초(1.875배)였습니다. 이 값은 해당 검증 설정의 업데이트 시간이며 C40
본 학습의 속도 측정은 아닙니다. [검증 기록](../artifacts/target_parallel_lengths_gpu46_verification_20261028.json)에
실제 shape와 설정, 소스 해시를 보관했습니다. CPU 전체 테스트 477개도 통과했습니다.

기존 96-96 학습 checkpoint에서 시작하려면 **새 run**에 `--init-from`을
사용합니다. 길이 분포를 바꾸는 것은 같은 실험의 정확한 재개가 아니므로
`--resume`으로 길이 설정을 변경할 수 없습니다.

```bash
python scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full40_lengths.yaml \
  --init-from runs/synthetic/OLD_RUN/last.pt --load-parts both \
  --run runs/synthetic/lengths_finetune --max-updates 1000

# 같은 길이 분포로 중단된 학습 재개: checkpoint 설정을 자동 사용
python scripts/synthetic_experiments.py train \
  --run runs/synthetic/lengths_finetune \
  --resume runs/synthetic/lengths_finetune/last.pt --max-updates 2000
```

Sampler의 길이 순서, 조합별 corpus 위치, noise RNG를 checkpoint에 저장합니다.
`history.csv`의 `length_pairs`, `forecast_values`와 `training_summary.json`의
`throughput.corpus_exposure`에서 실제 길이별 학습량을 확인할 수 있습니다.

Synthetic validation의 `num_episodes`는 **각 길이 조합당** 개수입니다.
채널 혼합까지 사용하면 각 길이×채널 조합당 개수입니다. 매번 동일한 검증
episode와 noise로 평가하고, 길이별 `lengths` 점수와 전체 macro 평균을
기록합니다. 길이별 평균을 균등하게 반영하여 `best.pt`를 선택합니다.
실제 데이터 validation을 별도로 허용한 경우에는 기존 `data.lookback/horizon`
설정을 사용합니다.

## 검증과 평가

```bash
# 실제 다섯 L/H를 작은 CPU 모델로 학습/검증하고 재개 일치 확인
python scripts/length_mixture_smoke.py --out runs/synthetic/length_smoke

# GPU에서 모든 학습 길이의 실제 LimiX 메모리/시간을 확인 (학습 corpus 불필요)
python scripts/synthetic_experiments.py profile \
  --config configs/experiment/synthetic_full40_lengths.yaml \
  --out runs/synthetic/length_profile.json --device cuda:0

# 학습 checkpoint를 특정 context와 horizon으로 ETTh validation 평가
python scripts/synthetic_experiments.py evaluate \
  --checkpoint runs/synthetic/lengths_both/best.pt \
  --datasets ETTh1 ETTh2 --split val --context-length 672 --horizon 192 \
  --out runs/synthetic/lengths_both/eval_l672_h192
```

모의 학습은 기능 검증용 `test_fixture` 데이터와 `debug_ridge` backend를
사용합니다. 공식 corpus 학습의 성능 향상이나 실제 LimiX의 GPU 메모리
적합성을 입증하는 실험은 아닙니다. 같은 optimizer update 수라도 accumulation과
평균 길이가 다르면 데이터 노출량과 계산량이 달라집니다.
