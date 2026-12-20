# 예측 백본 선택과 Causilo 1.5

프로젝트 루트에서 실행합니다. 새 실험은 기존 YAML을 그대로 써도 되고, 명령행에서 백본 프리셋 전체를 바꿀 수도 있습니다. 여러 설정을 바꾸려면 백본 선택을 먼저 지정합니다.

| 설정 | 백본 | 준비 |
| --- | --- | --- |
| `--set backbone=limix16m` | LiMiX-16M | [기본 설치 안내](../README.md) |
| `--set backbone=causilo15` | Causilo 1.5 회귀 모델 | 아래 설치 절차, `policy.mode=frozen` |
| `--set backbone=mlp` | 공유 MLP | 고정 길이 실험에서 사용 |
| `--set backbone=debug` | 디버그용 ridge | 디버그를 허용한 설정에서만 사용 |

## Causilo 준비

[모델 라이선스](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE)를 확인하고, 프로젝트의 Python 3.12 환경에서 실행합니다. LiMiX 체크포인트는 필요하지 않습니다.

```bash
python scripts/bootstrap_causilo.py
export PYTHONPATH="$PWD/vendor/causilo15:${PYTHONPATH:-}"
python scripts/bootstrap_causilo.py --check-only
OMP_NUM_THREADS=1 python -m pytest -q tests/test_causilo.py tests/test_backbone_selection.py
```

`bootstrap_causilo.py`는 패키지를 `vendor/causilo15`에 따로 설치하고 모델 파일을 `assets/checkpoints/causilo15`에 받아 SHA256을 확인합니다. 새 셸에서는 위의 `export`를 다시 실행합니다. [공식 패키지](https://pypi.org/project/causilo/1.5.1/)는 PyTorch 2.13 이상을 요구합니다. 이 프로젝트는 기존 PyTorch 2.9.1 환경에서 1.5.1 내부 신경망 모듈만 쓰도록 의존성을 분리했습니다. 공식 estimator 전체의 호환성을 가정하지 않습니다.

## 기존 실험 설정에서 전환

```bash
python scripts/synthetic_experiments.py check-config \
  --config configs/experiment/synthetic_full40.yaml \
  --set backbone=causilo15 --set policy.mode=frozen \
  --set backbone.task_chunk_size=2 --set training.target_chunk_size=2
```

`backbone.task_chunk_size`는 추론 시, `training.target_chunk_size`는 합성 학습 시 한 번에 처리하는 타깃 수입니다. GPU 메모리가 부족하면 둘 다 1로 낮춰 새 실험을 시작합니다. YAML에서는 기존 실험 파일 다음에 `../backbone/causilo15.yaml`을 include합니다. 다른 백본의 가중치 경로와 LoRA 옵션은 승계하지 않습니다.

## 한 GPU에서 시간 특징 생성기 학습

[에피소드 병렬 설정](../configs/conditional_events/episode_parallel_causilo15.yaml)은 두 프로세스가 GPU 한 장을 공유합니다. 업데이트마다 32개 에피소드를 사용하고, 합성 검증 패널 1,024개에서 매 1,000회마다 정규화 MSE를 평가합니다. 최대 50,000회까지 학습하며 백본은 끝까지 고정합니다.

[합성 코퍼스](../README_SYNTHETIC.md)의 `timepfn40_train`, `timepfn_train`, `timepfn40_validation`과 [태스크 입력](../scripts/task_adapt/README.md)의 `tasks.json` 및 `train.npy`가 필요합니다. 입력 디렉터리에는 295개 벤치마크 태스크의 형상과 긴 예측 구간용 합성 시계열을 둡니다. 실제 벤치마크의 정답은 사용하지 않습니다.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ROOT=runs/synthetic/causilo15_frozen_example
INPUT=assets/synthetic/benchmark_input
mkdir -p "$ROOT"
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/train_episode_parallel.py --share-gpu \
  --config configs/conditional_events/episode_parallel_causilo15.yaml \
  --set "episode_parallel.benchmark_input=$PWD/$INPUT" \
  --run "$ROOT/train" --validation-manifest "$ROOT/validation_episodes.json"
```

`train/status.json`에서 진행 상태를 확인합니다. 중단 후 같은 입력, 소스와 설정으로 위 명령에 `--resume "$ROOT/train/last.pt"`를 붙여 재개합니다. 백본 변경은 새 실행에서만 합니다. 고정된 PFN의 체크포인트에는 원본 가중치를 중복 저장하지 않습니다. 복원 시 원본 모델의 해시와 실제 상태를 검증합니다.

## 구현 범위

[어댑터](../src/pfn_ts/backbones/causilo.py)가 연속형 특징과 레이블을 관측 구간 통계로 정규화합니다. 하나의 모델에서 [공식 단일 모델 평균](https://github.com/nums-ai/causilo/blob/9507adc1a700b8f39a80355f7e18be3eb232b85c/src/causilo/v1_5/execution/quantiles.py#L45-L53)에 맞춰 999개의 분위수를 점 예측으로 줄입니다. 최종 출력은 `[B,H,C]`입니다. 앙상블과 범주형 전처리는 사용하지 않습니다. ECDF 순위는 미분하지 않으며 연속형 값 경로로 입력 기울기가 전달됩니다. GPU 검증에도 학습과 동일한 PyTorch SDPA 경로를 사용합니다.

새 스칼라 PFN을 추가할 때는 [ScalarBackbone](../src/pfn_ts/backbones/base.py)의 `forward_scalar`와 `identity`를 구현하고 [레지스트리](../src/pfn_ts/backbones/registry.py)의 `NATIVE_PFNS`에 등록합니다. 여기에 등록하는 백본은 외부 원본에서 동일한 가중치를 복원할 수 있어야 합니다. 설정은 `configs/backbone/<이름>.yaml`에 둡니다. 자체 모듈을 시험할 때에는 기존 `plugin` 팩토리도 사용할 수 있습니다.
