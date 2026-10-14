# Backbone 교체 및 fine-tuning 계약

## Adapter interface

`src/pfn_ts/backbones/base.py`:

```python
class ScalarBackbone(nn.Module, ABC):
    def forward(self, x_context, y_context, x_query):
        # x_context: [N_tasks,L,P]
        # y_context: [N_tasks,L]
        # x_query:   [N_tasks,H,P]
        # return:    [N_tasks,H], INPUT y_context와 같은 정규화 단위
        ...
    def adaptation_modules(self, mode, last_n):
        # 학습을 허용할 실제 nn.Module list
        ...
    def identity(self):
        # adapter/version/weights hash/source hash/preprocessing
        ...
```

### 반드시 지킬 것

1. query label을 요구하지 않습니다. 필요하면 NaN mask를 adapter 내부에서 만듭니다.
2. input X까지 gradient를 유지합니다. inference numpy API, detach, 전체 no_grad는 금지합니다.
3. 내부 normalization을 추가했다면 출력 단위를 y_context 입력 단위로 되돌립니다.
4. native bucket/quantile head이면 검증한 differentiable mean 등을 Tensor로 반환합니다. argmax로 gradient를 끊지 않습니다.
5. context/query 통계 정책을 기록합니다. query-dependent preprocessing이 있으면 prefix equality를 자동 주장하지 않습니다.
6. checkpoint를 strict하게 load하고 코드/weight 식별자를 저장합니다.
7. `full`/`head`/`last_blocks`를 지원하지 못하면 NotImplementedError로 명시적으로 실패합니다.

## 플러그인으로 새 adapter를 추가

새 파일 `src/pfn_ts/backbones/my_pfn.py`에서 실제 pretrained 모델을 연결한 `ScalarBackbone` subclass와 `build(checkpoint, ...)` factory를 작성합니다. 다음 YAML을 만들면 trainer/model 수정 없이 import할 수 있습니다.

```yaml
backbone:
  name: plugin
  factory: pfn_ts.backbones.my_pfn:build
  factory_kwargs:
    checkpoint: assets/checkpoints/my_pfn/weights.pt
  task_chunk_size: 1
  checkpoint_tasks: true
  feature_seed: 12345
  feature_normalization: native
```

이 예시는 계약 설명이며 **my_pfn.py 구현은 포함하지 않았습니다**. TabPFN/TabICL adapter도 각각 해당 공식 버전의 differentiable Tensor forward와 postprocessing을 연결해야 합니다. 저장소 이름만 바꾸어 작동하지 않습니다.

## LimiX adapter의 현재 범위

- Official LimiX-16M, scalar MSE regression core.
- Official source/weights are external assets. Code is not copied into this ZIP.
- bootstrap: checkpoint hash → compatible official commit → strict state_dict → actual forward/backward → manifest.
- Missing architecture key에 추측값을 넣지 않음. bucket head는 이 adapter에서 명시적으로 거부.
- `feature_normalization=native`: core의 tensor preprocessing을 그대로 사용. sklearn ensemble/retrieval 없음.
- Legacy flash_attn API를 pure PyTorch SDPA로 구현하는 `flash_compat.py` 사용. 지원하지 않는 kernel option은 거부. 실제 FlashAttention binary는 설치하지 않음. 표준 dense/packed/varlen 및 GQA 경로를 unit test함; 실제 native 호출은 bootstrap으로 확인해야 함.
- 코드 일부 revision의 inference inplace 연산 때문에 safe training arithmetic을 선택하되 dropout=0, requires_grad 정책 별도.
- feature positional random numbers는 고정 seed/isolated RNG로 통제. 새로운 module 초기화 seed와 다름.
- state_dict parameter뿐 아니라 persistent buffer hash도 기록. per-call normalization 등 nonpersistent working cache는 학습된 state와 구분.

Checkpoint/source drift는 실행을 중단시킵니다. 다음을 금지합니다: random checkpoint로 silently fallback, failed regression head를 임의로 재초기화, `strict=False`, loader에 새 tf_* default 추가.

## Fine-tuning 정책

`configs/policy/`와 adapter의 `adaptation_modules()`가 책임집니다.

- frozen: PFN 모든 parameter requires_grad=False
- head: reg_y_decoder만
- last_blocks: reg_y_decoder + transformer_encoder.layers 마지막 N개
- full: core 전체

Optimizer에는 generator LR와 PFN LR를 별도 group으로 넣습니다. Frozen run은 new-module state만 저장하고 pretrained 외부 자산의 identity를 함께 기록합니다. Partial/full run은 변경된 backbone state도 저장합니다. 모델 공개 시 외부 pretrained weight/derivative의 원래 라이선스를 별도로 따라야 합니다.

Freeze 시 `.eval()`만 호출하는 것으로 충분하지 않습니다. requires_grad와 optimizer selection을 검사해야 합니다. 반대로 input gradient를 필요로 하면 PFN 전체를 no_grad로 감싸면 안 됩니다. [S3]

## 추가 adapter 승인 전 확인 목록

- 진짜 weights strict load, actual checkpoint identity
- scalar forward shape와 output units
- X_c/X_q gradient nonzero
- frozen state equality after optimizer steps
- dropout/evaluation deterministic repeats
- query prefix / query batch independence 측정
- checkpoint resume and policy selection
- B0/B1/B2가 같은 native preprocessing 사용

새 adapter의 native GPU 통합 검증을 통과하기 전에는 "지원 완료"로 표시하지 않습니다.
