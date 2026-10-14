# 구조와 module 경계

## 1. Model은 정답을 입력받지 않는다

```python
@dataclass(frozen=True)
class ForecastInputs:
    z_context: Tensor  # [B,L,C], 관측값
    t_context: Tensor  # [B,L], 관측 timestamp
    t_query: Tensor    # [B,H], 미래 timestamp만

prediction = model(inputs)   # [B,H,C]
loss = ((prediction - future_target) / train_std).square().mean()
```

`EpisodeBatch.target`는 loader/trainer/evaluator의 소유입니다. 새 모듈과 backbone은 이를 받지 않습니다. Train split 안의 미래값은 supervised loss로 사용해도 됩니다. validation/test 정답은 optimizer update에 사용하지 않습니다.

## 2. Shape 흐름

1. `ContextNormalizer`: 관측값에서 mu/std를 구함. `z_norm=[B,L,C]`.
2. `TimeFeatures`: forecast origin=마지막 관측 시점. periods=[6,24,168,720] hours.
   `psi=[relative_time/96, sin(periods), cos(periods)]`, dimension=9.
   전체 요청 H로 normalization하지 않음. 유한 horizon lookup table 없음.
3. `BasicTemporalFeatures`: value/time embedding 후 B*C independent streams의 shared temporal Transformer.
   `R=[B,C,L,64]`. Variable axis/관측 time token을 유지. no cross-variable block.
4. 시간 query에서 shared Q, R에서 shared K/V → multi-head cross-attention.
   `h=[B,L+H,C,64]`. Learned readout slot이 없는 single timestamp query.
5. Shared `Linear(64,4,bias=False)` → `[B,L+H,C,4]`.
6. C와 p를 concat하고 psi를 붙임 → ETTh1의 공통 X `[B,L+H,37]`.
7. target j마다 같은 scalar adapter를 적용. 공통 X는 동일, context y만 달라짐.
8. Context normalization을 역변환해 raw-unit `[B,H,C]` prediction 반환.

`shared`는 동일 weight를 variable마다 적용한다는 뜻이지 서로 다른 variable representation을 평균낸다는 뜻이 아닙니다. Fixed-column Linear(C*p,d)는 사용하지 않습니다. C가 달라지면 PFN 입력 column 수가 달라집니다. 실제 backbone의 feature 제한과 비용은 별도입니다.

## 3. 모듈 간 책임

- `data/episodes.py`: bytes→값/timestamps/split→episode. 모델을 모름.
- `modules/*`: 관측 inputs→X. PFN 구현/다운로드/체크포인트를 모름.
- `backbones/*`: scalar supervised ICL Tensor 계약. ETT/splits를 모름.
- `model.py`: context normalization, feature 생성, target-task packing, inverse normalization.
- `engine/trainer.py`: optimizer/loss/train+val/checkpoint. backbone 내부 class를 모름.
- `engine/evaluator.py`: rolling origins/metrics/artifacts. parameter를 업데이트하지 않음.
- `cli.py`: 설정과 명령 routing. algorithm logic을 넣지 않음.

새 encoder 실험은 `modules`만, backbone 교체는 `backbones`만 바꾸는 것이 원칙입니다. 두 변경을 한 파일에서 처리하지 않습니다.

## 4. Gradient 경로

`loss -> scalar PFN -> X_context/X_query -> shared projection -> cross-attention -> R encoder`.

Frozen PFN은 `requires_grad=False`만 설정합니다. 학습 중 이 forward를 `no_grad`, `inference_mode`, `.detach()`나 `.numpy()`로 감싸면 안 됩니다. Evaluation은 전체 gradient가 불필요하므로 `no_grad`를 씁니다.

외부 LimiX 일부 revision은 eval residual을 inplace로 구현합니다. Adapter는 미분 가능한 training arithmetic을 사용하되 dropout=0으로 고정하고 freeze 여부는 requires_grad로 제어합니다. `core.training=True`를 보고 weight가 fine-tuning되고 있다고 해석하지 마세요. BatchNorm이 있으면 안전하지 않으므로 해당 checkpoint를 거부합니다.

## 5. Target task packing과 메모리

`B` episode × `C` target을 `[B*C,L,P]` scalar task로 만듭니다. 실제 weight는 하나입니다.

- `task_chunk_size`: 한 번에 처리할 target task 수.
- `checkpoint_tasks`: PFN call의 activation checkpointing, 기본 true.

Task를 하나씩 계산해도 마지막 loss.backward까지 모든 activation을 보관하면 메모리가 충분히 줄지 않습니다. 그래서 기본은 non-reentrant checkpointing으로 backward 때 PFN을 재계산합니다. 실제 성능/메모리는 환경에서 확인하세요. Frozen PFN이라고 input-backward activation이 없어지는 것은 아닙니다.

현재 구현은 FP32, no AMP, single GPU입니다. 속도 최적화 전에 strict weights + gradient + deterministic equality를 먼저 확인합니다.

## 6. 이번 버전에 의도적으로 없는 것

- vector target native head, multi-Y-token backbone 변경
- output-side target attention
- imputation 기반 forecasting
- autoregressive rollout / block-wise 예측
- pretrained backbone의 ensemble/retrieval/categorical sklearn pipeline
- 여러 실제 데이터셋을 섞는 foundation training
- synthetic scientific pretraining pipeline

CPU unit-test fixture generation은 데이터 경로를 검사하기 위한 임의 작은 행렬이며 연구용 synthetic time series prior가 아닙니다.
