# 구조와 module 경계

## 1. Model은 정답을 입력받지 않는다

```python
@dataclass(frozen=True)
class ForecastInputs:
    z_context: Tensor  # [B,L,C], 관측값
    t_context: Tensor  # [B,L], 전체 시계열 시작부터 elapsed hours
    t_query: Tensor    # [B,H], 알려진 미래 시점의 elapsed hours
    time_features_context: Tensor | None = None  # [B,L,14] in the new mode
    time_features_query: Tensor | None = None    # [B,H,14] in the new mode

prediction = model(inputs)   # [B,H,C]
loss = ((prediction - future_target) / train_std).square().mean()
```

`EpisodeBatch.target`는 loader/trainer/evaluator의 소유입니다. 새 모듈과 backbone은 이를 받지 않습니다. `time_features_*`는 관측값과 무관한 날짜·순번 메타데이터이며, 개별 episode에서는 배치 축을 제외합니다. Train split 안의 미래값은 supervised loss로 사용해도 됩니다. validation/test 정답은 optimizer update에 사용하지 않습니다.

## 2. Shape 흐름

1. `ContextNormalizer`: 관측값에서 mu/std를 구함. `z_norm=[B,L,C]`.
2. `build_time_features(module_cfg)`가 `module.time_feature_mode`에 따라 시간 표현을 선택합니다.
   새 YAML의 기본값 `continuous_calendar14`는 episode 행 순서와 실제 elapsed를 알려진
   context+query 전체에서 각각 [-1,1]로 정규화하고, minute/hour/day/week/month/year의
   실제 달력 경계에서 계산한 12개 연속 sin/cos를 붙여 `psi=[B,L+H,14]`를 만듭니다.
   Raw 14개에 LayerNorm을 하지 않고 learnable projection으로 직접 보냅니다.
   CSV의 실제 날짜 또는 명시적 synthetic pseudo-timestamp를 사용합니다.
   H나 query 집합을 바꾸면 running 두 열은 다시 계산합니다. Calendar 12개는 항상 그대로 유지합니다.
   기존 `running_calendar` checkpoint는 전체 시계열의 running 좌표와 숫자 연도를 포함한
   이전 19차원 표현 및 learned-path LayerNorm을 그대로 사용합니다.
   `relative`는 마지막 관측 시점을 기준으로 `tau/96`과 `[6,24,168,720]`시간 주기의
   sin/cos를 붙인 기존 9차원입니다. 저장된 설정에 selector가 없는 기존 체크포인트도 `relative`입니다.
   열 순서·timezone·경계·호환성은 [14차원 가이드](CONTINUOUS_CALENDAR14.md)에 정의합니다.
3. `TemporalFeatureGenerator`: value/time embedding 후 B*C개 변수별 stream의 shared temporal Transformer.
   `R=[B,C,L,64]`. 각 변수가 관측한 L개 시점 사이에서 attention을 계산합니다.
4. `ChannelInteractionBlock`: 관측 시점마다 C개 변수 사이에서 self-attention을 계산합니다.
   `[B,C,L,64] → [B*L,C,64] → [B,C,L,64]`이며 미래 관측값은 들어가지 않습니다.
5. 시간 query에서 shared Q, R에서 shared K/V → multi-head cross-attention.
   `h=[B,L+H,C,64]`. Learned readout slot이 없는 single timestamp query.
6. Shared `Linear(64,4,bias=False)` → `[B,L+H,C,4]`.
7. C와 p를 concat하고 psi를 붙임 → 공통 X `[B,L+H,P]`, `P=d_psi+4*C`.
   새 14차원 모드에서 ETTh의 C7은 P=42, C40은 P=174, C160은 P=654입니다.
   기존 19차원 모드는 47/179/659, 9차원 모드는 37/169/649입니다.
8. Backbone이 공통 `[B,L,P]`, 정규화한 관측값 `[B,L,C]`, query `[B,H,P]`를 받아 `[B,H,C]`를 반환합니다.
   PFN은 내부적으로 target j마다 같은 scalar adapter를 적용합니다. 공통 X는 동일하고 context y만 달라집니다.
9. Context normalization을 역변환해 raw-unit `[B,H,C]` prediction 반환.

`shared`는 동일 weight를 variable마다 적용한다는 뜻이지 서로 다른 variable representation을 평균낸다는 뜻이 아닙니다. Fixed-column Linear(C*p,d)는 사용하지 않습니다. C가 달라지면 PFN 입력 column 수가 달라집니다. 실제 backbone의 feature 제한과 비용은 별도입니다. B0는 learned feature 없이 선택한 psi만 사용하므로 새 모드의 P=14, 기존 모드는 P=19 또는 9입니다.

`continuous_calendar14`는 14차원 메타데이터를 요구하며 상수 calendar 열도 제거하지 않습니다.
9/19→14 변경은 time embedding과 query projection의 입력 shape와 의미를 바꾸므로 새 frontend를
새 run에서 학습해야 합니다. 기존 checkpoint의 평가·resume는 저장된 시간 모드를 유지합니다.

## 3. 모듈 간 책임

- `data/continuous_calendar.py`: 실제 달력 경계→12개 phase, episode-local running 두 열→14차원 표. 값/정답을 받지 않음.
- `data/calendar.py`: 기존 19차원 checkpoint 호환 생성기.
- `data/episodes.py`: bytes→값/timestamps/split→episode. Calendar12를 cache하고 crop마다 running 값을 생성.
- `synthetic/corpus.py`: 기존 target/crop/noise와 elapsed mapping을 유지하며 명시적 pseudo-timestamp를 사용.
- `modules/*`: 관측 inputs→X. PFN 구현/다운로드/체크포인트를 모름.
- `backbones/*`: 공통 multi-output Tensor 계약 및 PFN 내부 scalar target-task packing. ETT/splits를 모름.
- `model.py`: context normalization, 시간 메타데이터 전달, feature 생성, 공통 backbone 호출, inverse normalization.
- `engine/trainer.py`: optimizer/loss/train+val/checkpoint. backbone 내부 class를 모름.
- `engine/evaluator.py`: rolling origins/metrics/artifacts. parameter를 업데이트하지 않음.
- `synthetic/runner.py`, `synthetic/optimization.py`: synthetic 학습·identity/checkpoint 및 전체 target loss의 메모리 제한 역전파.
- `cli.py`: 설정과 명령 routing. algorithm logic을 넣지 않음.

새 encoder 실험은 `modules`만, backbone 교체는 `backbones`만 바꾸는 것이 원칙입니다. 두 변경을 한 파일에서 처리하지 않습니다.

## 4. Gradient 경로

`loss -> PFN/MLP -> X_context/X_query -> shared projection -> time-query cross-attention -> channel attention -> temporal encoder/value-time embedding`.

Frozen PFN은 `requires_grad=False`만 설정합니다. 학습 중 이 forward를 `no_grad`, `inference_mode`, `.detach()`나 `.numpy()`로 감싸면 안 됩니다. Evaluation은 전체 gradient가 불필요하므로 `no_grad`를 씁니다.

외부 LimiX 일부 revision은 eval residual을 inplace로 구현합니다. Adapter는 미분 가능한 training arithmetic을 사용하되 dropout=0으로 고정하고 freeze 여부는 requires_grad로 제어합니다. `core.training=True`를 보고 weight가 fine-tuning되고 있다고 해석하지 마세요. BatchNorm이 있으면 안전하지 않으므로 해당 checkpoint를 거부합니다.

## 5. Target task packing과 메모리

모든 backbone의 외부 규약은 `[B,L,P], [B,L,C], [B,H,P] -> [B,H,C]`입니다.
PFN은 내부에서 `B` episode × `C` target을 scalar task로 만들며, 실제 weight는 하나입니다.
각 task는 모든 P개 feature를 유지합니다. MLP/plugin은 같은 외부 규약으로 native multi-output을 반환할 수 있습니다.

- `task_chunk_size`: 한 번에 처리할 target task 수.
- `checkpoint_tasks`: PFN call의 activation checkpointing, 기본 true.

일반 예측 경로는 설정에 따라 non-reentrant activation checkpointing을 사용합니다.
Synthetic 학습의 scalar PFN 경로는 feature generator graph를 한 번 만들고, target chunk마다
PFN loss/backward를 실행해 X의 gradient를 모은 뒤 feature generator에 한 번 역전파합니다.
각 chunk의 PFN graph를 해제하므로 마지막 target까지 모든 activation을 보관하지 않습니다.
Frozen PFN도 입력 X에 대한 미분을 유지합니다. Native multi-output backend는 일반 backward를 사용합니다.

기본 synthetic 구현은 FP32/no AMP이며, frozen PFN과 학습하는 frontend 조합에서
여러 GPU에 target task를 분배할 수 있습니다. 시간·채널 feature table은 공통으로 유지하고,
GPU별 X gradient를 합쳐 같은 frontend에 역전파합니다. 실제 실행 조건과 검증은
[synthetic 가이드](../README_SYNTHETIC.md)를 참고하세요.

## 6. 제공하지 않는 forecasting 경로

- 원본 scalar PFN core의 multi-Y-token 구조 변경
- output-side target attention
- imputation 기반 forecasting
- autoregressive rollout / block-wise 예측
- pretrained backbone의 ensemble/retrieval/categorical sklearn pipeline
- 여러 실제 데이터셋을 섞는 foundation training

실제 synthetic corpus 생성·학습 경로와 CPU unit-test fixture는 구분합니다.
작은 무작위 fixture는 구현 검사용이며 연구용 synthetic prior나 forecasting 성능 결과를 뜻하지 않습니다.
