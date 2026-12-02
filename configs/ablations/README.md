# TimePFN synthetic event × seasonal residual ablation

이 suite는 `configs/experiment/synthetic_continuous14_shape_calendar.yaml`의
현재 synthetic trainer 설정을 상속하고, 학습된 기존 frontend를 가져오지 않고
같은 seed의 새 frontend에서 시작합니다. GPU를 미리 예약하지 않으므로 실행 전
`nvidia-smi`로 사용 중인지 다시 확인하세요. Suite의 A=2, B=3, C=4, D=5는
초기 실험의 역사적 기본 배정이며 현재 사용 권한이나 유휴 상태를 뜻하지 않습니다.
각 arm은 단일 GPU를 사용합니다. 아래처럼 실행 전에 허용된 device를 명시하세요.

| Arm | Event prior | Seasonal residual |
| --- | --- | --- |
| A | off | off |
| B | on | off |
| C | off | on |
| D | on | on |

공통 source corpus는 C=40이고 working config의 channel mix는 7/16/24/40,
context mix는 96/192/336/512, horizon은 96입니다. 각 microbatch의 모든 target을
loss에 사용하며 4 microbatch의 gradient를 모읍니다. 학습률은 3e-6, optimizer는
AdamW입니다. TimePFN의 generator 좌표는 `linspace(0,1,T)`이고 corpus manifest의
명시적 `step_hours=1.0`을 모델 timestamp로 매핑합니다. Residual 후보 주기는
6/24/168/720시간이며 관측 길이에 따라 유효한 주기만 사용합니다. 모델 입력 및
loss에는 관측 context의 표준편차와 1e-3 floor를 사용합니다.

고정 validation은 서로 독립인 validation corpus의 clean, transient, shift,
suppression, hold 패널이며 가중치는 순서대로 0.50/0.15/0.10/0.15/0.10입니다.
사건 패널은 context에서 사건이 실제 보이는 조건으로 구성하며, 미래 복귀 여부는
선택에 쓰지 않습니다. 이 패널은 실제 test 분포의 추정치가 아닙니다. Profile별
기본 budget은 smoke=2, proxy=1,000, full=상속된 1,000,000 optimizer updates입니다.
Smoke/proxy validation은 L×C 그룹당 2개 base episode와 다섯 family를 사용합니다.
따라서 validation 한 번에 160개 episode를 평가하며, full은 상속한 16개를 사용해
1,280개 episode를 평가합니다. GPU와 현재 부하에 따라 validation이 오래 걸립니다.
Smoke의 초기 패널에서 suppression/hold 일부는 context가 완전히 평탄했다가 미래에
변하기 때문에, 기존 1e-3 context-scale floor로 나눈 validation MSE가 매우 큽니다.
가중 선택 점수가 이 사례에 크게 좌우될 수 있으므로 family별 점수도 확인하세요.
이번 구현은 기존 loss 정책을 유지하며 floor나 family 가중치를 임의로 바꾸지 않습니다.

아래 명령은 **한 번에 선택한 arm 하나만** 실행합니다. 네 arm을 비교하려면
각각 별도 셸에서 같은 profile과 seed로 시작하세요. 예를 들어 A 대신 B, C, D를
입력하면 나머지 실험이 독립적으로 실행됩니다.

```bash
# 클론한 pfn_ts_lab 저장소 루트에서 실행한다.
conda activate pfn-ts
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ARM=A                    # A / B / C / D 중 하나
PROFILE=proxy            # proxy 또는 full
DEVICE=cuda:4            # 실행 전 사용 권한과 GPU 상태를 확인하고 변경한다.
python scripts/run_ablation.py --arm "$ARM" --stage inspect --profile "$PROFILE" --device "$DEVICE"
python -u scripts/run_ablation.py --arm "$ARM" --stage train --profile "$PROFILE" --device "$DEVICE"
```

`--stage smoke`는 arm마다 두 update만 수행하며 별도 `smoke` 경로를 사용합니다.
이미 결과가 있는 경로를 덮어쓰지 않습니다. 중단된 학습은 같은 arm/profile/seed의
`last.pt`로 재개합니다. 완료된 run은 다시 재개하지 않습니다.

```bash
RUN="runs/ablations/event_seasonal_v1/$PROFILE/$ARM/seed_0"
python -u scripts/run_ablation.py --arm "$ARM" --stage train --profile "$PROFILE" --device "$DEVICE" \
  --resume "$RUN/last.pt"
```

학습 완료 후 해당 arm의 `best.pt`만 평가합니다. 두 평가 결과는 서로 다른 폴더에
기록되고 기존 evaluator의 표준 ETTh test split, stride=96, train 표준편차 metric을
사용합니다. Seasonal baseline-only도 동일 origin에서 따로 평가합니다.

```bash
python -u scripts/run_ablation.py --arm "$ARM" --stage evaluate --profile "$PROFILE" --device "$DEVICE" \
  --checkpoint "$RUN/best.pt" --datasets ETTh1 ETTh2 --context-len 96 --pred-len 96 --stride 96
python -u scripts/run_ablation.py --arm "$ARM" --stage evaluate --profile "$PROFILE" --device "$DEVICE" \
  --checkpoint "$RUN/best.pt" --datasets ETTh1 ETTh2 --context-len 512 --pred-len 96 --stride 96
python scripts/compare_ablations.py --suite-dir "runs/ablations/event_seasonal_v1/$PROFILE"
```

Run에는 `config.json`, `run_manifest.json`, `initial.pt`, `best.pt`, `last.pt`,
`history.csv`, `validation/`, `validation_episodes.json`, `pairing_lineage.json`,
해당하는 `event_stats.json`과 `baseline_stats.json`이 남습니다. 평가 결과는
`evaluation/L{L}_H96_s96/evaluation.csv`와 원본 evaluator의 상세 결과에 남습니다.
Compare는 완료된 호환 run만 읽고 누락된 arm을 자동 실행하지 않습니다.

기존 CLI는 `scripts/synthetic_experiments.py` → `synthetic/cli.py` → `runner.py`를
사용합니다. 본 launcher는 같은 runner와 evaluator를 호출합니다. 사건은
`synthetic/corpus.py`에서 crop 전 full trajectory에 적용하며, seasonal baseline은
`modules/seasonal.py`와 `model.py` 및 full-target optimization 경로에 연결됩니다.
내부 데이터는 실제 관측만 모델에 들어가고 event metadata와 미래 target은 들어가지
않습니다. 불규칙 context timestamp는 seasonal residual이 명시적으로 거부합니다.
