# ETTh1 96→96 첫 실험 protocol

## Split 정의

0-based half-open interval을 사용합니다.

| split | targets가 속해야 하는 index interval |
|---|---|
| train | [0,8640) |
| val | [8640,11520) |
| test | [11520,14400) |

origin `o`는 첫 query index입니다. Context `[o-L,o)`, target `[o,o+H)`.

Train L96/H96: origins 96…8544 inclusive, 8449개. 마지막 train target index는 8639입니다. Val의 첫 target은 8640. 따라서 마지막 train episode가 validation 96개를 참조하는 상황은 없습니다.

Val/test context가 앞 split에 걸치는 것은 기본 허용합니다. 실제 forecast origin 이전에 알려진 값이기 때문입니다. Test 내부에서도 뒤쪽 origin은 앞서 관측된 test 값으로 context를 구성할 수 있지만, parameter update는 하지 않습니다. 한 origin의 96-step 예측 도중 미래 실제값을 새 입력으로 넣지는 않습니다.

이 overlap까지 제외해야 하는 별도 실험은 `data.allow_context_before_split=false`로 명시하되 baseline에도 동일하게 적용하세요.

## 공정한 비교

B0는 time-only / B1은 B2 초기화 / B2는 학습한 feature generator입니다. 같은 pretrained blob, code revision, feature random seed, context normalization, split, evaluation origins/stride를 사용합니다.

B0에는 learned column이 없으므로 PFN token 수가 B2와 같지는 않습니다. B1이 같은 architecture/초기화이므로 B2−B1은 학습 효과를, B2−B0는 모듈을 넣고 학습한 실용적 효과를 봅니다. Perfect parameter/token-count matching까지 주장하지 않습니다.

기본 eval stride=24, 96→96일 때 val/test 각각 117 origins. 결과의 metric에 stride와 origin 수를 기록합니다. 논문과 비교하려면 동일 split/standardization/stride/horizon/target set/normalization/protocol을 먼저 맞춰야 합니다.

## Metric

Input scaling: 각 episode의 관측 96개에서 mean/std 계산. PFN은 이 정규화된 scalar context target을 봅니다. 예측은 raw units로 되돌립니다.

Loss 및 대표 metric: train 전체 8640개에서 구한 변수별 std로 raw error를 나눈 MSE/MAE. Test/val 분포에서 std를 구하지 않습니다. 각 variable의 metric/각 horizon의 metric도 같은 규칙입니다. 추가 raw MSE/MAE는 scale 차이가 크므로 주 지표와 혼동하지 마세요.

## Checkpoint 선택

Training process는 test를 평가하지 않습니다. Validation-best를 선택하고 초기화도 후보에 포함합니다. Initial보다 좋아지지 않았다면 summary.best_phase=initial, best_epoch=-1입니다. "학습한 model이 개선되었다"고 쓰면 안 됩니다.

Test 평가에는 명시적인 `--allow-test`가 필요합니다. 이 flag만으로 연구자의 반복 test 튜닝을 막을 수는 없으므로 validation에서 결정한 설정을 확정한 뒤 사용합니다.

## 단계별 판정

1. strict native-load + input-gradient probe: 모델이 실제로 연결되는가?
2. smoke: 모든 new parameter에 gradient가 존재하고 frozen state가 불변인가?
3. fixed 8 train episode: train loss가 감소하는가? → wiring/최적화 점검이지 일반화 증거 아님.
4. B0/B1/B2 val: B2가 B0/B1에 비해 어떤 개선을 만드는가?
5. best 선택 후 test: 이후 시간 구간에도 개선되는가?
6. 3 seeds와 horizon별 오차: initialization 변동성과 장기 성능.
7. validation에서 미학습 L/H 조합 stress test, 그다음 여러 데이터셋.

Train조차 학습되지 않는다면 먼저 input gradient/normalization/upstream dtype와 memory를 점검합니다. Train만 개선되고 val이 나빠지면 무조건 unfreeze하지 말고 overfit 가능성부터 봅니다. 부분 fine-tuning을 추가하면 time-only+부분FT 기준군도 따로 구현/비교해야 module 효과와 backbone 적응 효과를 구분할 수 있습니다. 현재 suite는 frozen 3군만 자동 실행합니다.

## 이번 실험이 주장할 수 없는 것

- zero-shot ETTh1 성능: new module을 ETTh1 train에서 학습했습니다.
- foundation generalization: 하나의 dataset/변수 의미만 학습했습니다.
- native LimiX ensemble benchmark 재현: single-core만 사용합니다.
- 임의 먼 미래의 정확도 보장: 모델이 query를 받을 수 있는 것과 외삽 정확도는 다릅니다.
- debug ridge/offline fixture 수치로 pretrained PFN의 성능을 추정하는 것.
