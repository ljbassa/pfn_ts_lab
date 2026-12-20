# PFN-TS Lab

관측 시계열에서 공통 temporal feature table을 만들고, pretrained scalar PFN을 사용해 각 변수를 예측하는 연구 프로젝트입니다. Synthetic prior로 학습한 체크포인트의 기본 평가는 **GIFT-Eval, TIME, fev-bench**를 사용합니다. 기존 ETTh1/ETTh2 실험도 재현할 수 있지만, 두 데이터셋의 점수만으로 모델의 일반화 성능을 판단하지 않습니다.

새 실험의 기본 시간 표현은 정규화된 running feature 2개와 연속 달력 sin/cos 12개를 합친 14차원입니다. 기존 9/19차원 체크포인트는 저장된 설정으로 읽습니다. 자세한 내용은 [시간 feature 가이드](docs/CONTINUOUS_CALENDAR14.md)를 참고하세요.

## 백본 선택

새 실험에서 `--set backbone=limix16m` 또는 `--set backbone=causilo15`를 지정하면 [백본 설정](configs/backbone) 전체를 교체합니다. Causilo 1.5는 가중치를 고정하고 시간 특징 생성기만 학습합니다. [설치 및 학습 예시](docs/BACKBONES.md)를 참고하세요.

## 시작하기

모델 코드와 가중치는 별도로 준비해야 합니다. Linux와 NVIDIA GPU 환경에서 예를 들면 다음과 같습니다.

```bash
git clone --branch main git@github.com:ljbassa/pfn_ts_lab.git
cd pfn_ts_lab
conda env create -f environment.yml
conda activate pfn-ts
bash scripts/install.sh cu126

# LiMiX를 선택한 경우 공식 라이선스를 읽고 동의한 후 실행합니다.
python scripts/bootstrap_limix.py --device cuda:0 --accept-limix-license
```

설치기는 공식 LimiX-16M 코드와 가중치를 받아 호환성, 가중치 해시, 입력 gradient를 검사합니다. 라이선스와 출처는 [SOURCES](docs/SOURCES.md), [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)를 참고하세요. 드라이버와 CUDA wheel이 맞는지 확인하고, 별도 환경에 설치하세요. 체크포인트나 데이터는 Git 저장소에 포함되어 있지 않습니다.

벤치마크에 필요한 패키지 설치와 버전 제약은 [벤치마크 안내](docs/BENCHMARKS.md)를 따르세요. GIFT-Eval/TIME의 upstream 의존성과 프로젝트의 NumPy 요구사항 사이에 충돌이 있으므로, 검증된 설치 방법과 그 한계를 확인해야 합니다.

Synthetic prior 준비, 학습, 체크포인트와 재개 방법은 [README_SYNTHETIC.md](README_SYNTHETIC.md)에 있습니다. 체크포인트에 기록된 데이터 노출과 선택 과정을 확인한 뒤 평가하세요. `debug_ridge`는 테스트용 모델이며 PFN 성능으로 보고할 수 없습니다.

## 벤치마크 평가

아래 예시는 이미 준비한 fresh synthetic 체크포인트와 벤치마크 환경을 사용합니다. `CHECKPOINT`, `PY`, `DEVICE`는 환경에 맞게 지정하세요. 96은 관측 구간의 최대 길이이며 각 태스크의 예측 길이는 벤치마크 설정을 따릅니다.

```bash
CHECKPOINT=runs/synthetic/your_run/best.pt
PY=.venv-bench/bin/python
DEVICE=cuda:0

# 먼저 각각 일부 인스턴스로 설치와 실행 경로를 확인합니다.
$PY -m pfn_ts.benchmarks gift --checkpoint "$CHECKPOINT" --device "$DEVICE" \
  --context-length 96 --dataset m4_weekly --term short --max-items 10 --download \
  --output-dir artifacts/benchmark_smoke/gift

$PY -m pfn_ts.benchmarks time --checkpoint "$CHECKPOINT" --device "$DEVICE" \
  --context-length 96 --dataset Global_Influenza/W --term short --max-items 10 --download \
  --output-dir artifacts/benchmark_smoke/time

$PY -m pfn_ts.benchmarks fev --checkpoint "$CHECKPOINT" --device "$DEVICE" \
  --context-length 96 --dataset epf_np --max-windows 1 \
  --output-dir artifacts/benchmark_smoke/fev
```

이 명령은 smoke 평가입니다. 일부 예측만 계산하므로 전체 데이터셋이나 벤치마크의 성능으로 보고하지 마세요. 전체 태스크와 예측 시점을 평가하려면 `--dataset`, `--term`, `--max-items`/`--max-windows`를 빼고 `--full`을 사용합니다. 다운로드와 평가는 오랜 시간과 충분한 저장 공간이 필요합니다.

```bash
$PY -m pfn_ts.benchmarks gift --checkpoint "$CHECKPOINT" --device "$DEVICE" \
  --context-length 96 --full --download --output-dir artifacts/benchmark_full/gift
$PY -m pfn_ts.benchmarks time --checkpoint "$CHECKPOINT" --device "$DEVICE" \
  --context-length 96 --full --download --output-dir artifacts/benchmark_full/time
$PY -m pfn_ts.benchmarks fev --checkpoint "$CHECKPOINT" --device "$DEVICE" \
  --context-length 96 --full --output-dir artifacts/benchmark_full/fev
```

각 실행은 새 output 디렉터리를 사용합니다. `protocol.json`의 상태, 태스크 및 윈도우 범위, 데이터와 체크포인트 출처를 결과와 함께 보관하세요. 데이터 재사용, 범위 제한, 평가 설정과 출력에 관한 상세 설명은 [벤치마크 안내](docs/BENCHMARKS.md)에 있습니다.

태스크별 재개 및 TabPFN-TS, TabPFN-TS-MV, Timestral, TimePFN, Chronos-2 비교 실행은 [비교 모델 평가 안내](docs/BASELINE_BENCHMARKS.md)를 참고하세요. 모델별 코드와 가중치는 별도로 준비해야 합니다.

## 점수 해석과 비교 조건

- **MASE**는 예측 오차를 관측 이력의 계절 naive 오차로 나눈 척도입니다. 여러 단위의 데이터셋을 비교할 때 raw MSE보다 유용하지만, 계절 주기와 분모 정의 및 집계 방식이 같아야 직접 비교할 수 있습니다. 분모가 매우 작거나 정의되지 않는 사례도 확인하세요.
- **MSE와 MAE**는 원래 값의 크기에 영향을 받습니다. 서로 다른 단위의 데이터셋에서 raw MSE의 크기만 비교하거나 평균해 일반적인 우열을 판단하지 마세요.
- 기본 GIFT 경로는 다변량 시계열을 단변량 항목으로 나누고, TIME과 fev 경로는 태스크의 target 채널을 함께 전달합니다. GIFT의 단변량 점수와 다변량 joint-context 실험을 구분하세요.
- 모델은 점 예측을 출력합니다. GIFT/TIME 공식 평가기의 분위수 입력에는 동일한 점 예측을 반복하므로, 여기서 나온 CRPS·quantile loss 등은 보정된 확률 예측 성능이 아닙니다. 기본 fev 경로는 점 예측 지표만 계산합니다.
- 다른 모델이나 논문과 비교할 때 데이터 및 버전, 예측 시점, context 길이, target 채널, 결측치 처리, 공변량 사용, metric과 집계 범위를 맞추세요. 일부 태스크나 다른 설정의 결과를 전체 리더보드 점수와 직접 비교할 수 없습니다. 테스트 데이터를 반복해 설계를 선택했다면 이를 보고해야 합니다.

LimiX 사전학습 데이터와 벤치마크 데이터의 중복 여부가 확인되지 않았다면, 벤치마크 결과를 완전한 데이터 비노출의 증거로 해석하지 마세요.

## 기존 ETT 실험과 추가 문서

- [ETT 실험과 데이터셋 전이](README_ETT_EXTENSION.md): 기존 ETTh1/2 및 ETTm 평가와 학습 경로.
- [기존 ETTh1 중심 README](README_LEGACY_ETTH.md): 이전 빠른 시작과 실험 명령 원본. 작성 당시의 검증 상태를 담은 과거 문서입니다.
- [Synthetic prior와 학습](README_SYNTHETIC.md): 기존 prior, 모델 설정, 학습 및 재개. 이 문서의 과거 ETTh 명령은 레거시 실험 기록입니다.
- [구조](docs/ARCHITECTURE.md) · [실험 설계](docs/EXPERIMENT.md) · [Backbone](docs/BACKBONES.md) · [검증 범위](docs/VERIFICATION.md).

기존 `scripts/evaluate_suite.sh`와 ETT CLI는 재현성을 위해 유지합니다. 새로운 성능 비교는 위 벤치마크 경로와 명시된 평가 프로토콜을 사용하세요.
