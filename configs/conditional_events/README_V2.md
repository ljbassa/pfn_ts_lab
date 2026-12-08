# Conditional events v2.1

`TIMEPFN_CONDITIONAL_EVENTS_IMPLEMENTATION_SPEC (1).md`의 새 SCM을 **별도 opt-in 경로**로 연결했다. 기존 `conditional_v1.yaml`, random-event A/B/C/D, 원본 GP/LMC 저장 파일은 유지한다. 기존 synthetic trainer, frontend, frozen LimiX, context-only normalization, loss와 optimizer를 재사용한다. Seasonal residual은 이 실험에서 꺼져 있다.

## 바뀐 생성 규칙

| 항목 | 기존 conditional v1 | 새 conditional v2 |
| --- | --- | --- |
| 파라미터 | 고정 beta=.8, delay=16 등 | 시스템마다 한 번 샘플하고 여러 trajectory/crop에 재사용 |
| 정상 구간 | 별도 causal carrier 없음 | response와 unaffected sentinel에 `kappa * delayed EMA` |
| 종료 | driver hysteresis의 하강 | onset load를 latch한 autonomous decay clock |
| 반복 | 최대 한 root가 있는 base를 선별 | 반복 root 허용, 같은 시스템 파라미터 유지 |
| Shock | 한 번의 impulse/tail | 새 impulse를 이전 decaying tail에 더함 |
| Shift | 첫 onset의 latch | 모든 onset의 step을 누적 |
| Suppression | 고정 gamma | 시스템별 gamma, 고정 generator center 주변 수축 후 관측 noise |
| Hold | 이전 관측값 유지 | noise를 포함한 직전 실제 관측값 유지, crop/chunk 경계에서도 그대로 |
| Clean | 이벤트를 넣지 않는 별도 branch | 전체 생성 후 quiet horizon을 분류, 과거 shift는 존재할 수 있음 |
| 경계 | 단일 이벤트 중심 audit | context 이전 원인, horizon 밖 release/onset, pending queue와 continuation state |

기본 prior는 L/H와 독립인 `window_independent_broad`다. tau는 LogUniform[2,64], delay는 정수 Uniform[2,160], theta_on은 Uniform[.35,1.25], theta_off/theta_on은 Uniform[.15,.65], gain은 LogUniform[2,6], gamma는 Uniform[.08,.60]이다. beta=exp(-1/tau)이며 normal EMA, clock, shock tail이 이를 공유한다. 부호가 있는 kappa와 onset load의 곱으로 shock/shift 크기를 정한다. Horizon에 맞춰 tau, delay, duration을 줄이지 않는다.

ARMED에서 EMA가 theta_on 이상이면 load를 저장한다. 이후 ACTIVE에서는 저장한 clock만 beta배로 감쇠한다. theta_off 이하가 되는 tick부터 inactive다. 해제 시 EMA가 아직 높으면 WAIT_RESET에서 기다리고, 낮은 상태를 지난 후에만 재무장한다. ACTIVE 도중의 낮은 입력은 나중 재무장 권한으로 저장하지 않는다. 첫 해제 tick에 다시 발화하지 않는다.

각 시스템의 기존 visible channel 중 driver 1개, sentinel 1개, response 1개 이상을 무작위 배정한다. 최소 C=3이다. Driver와 sentinel도 기존과 같이 예측 target에 포함된다. Response group은 한 family와 같은 gate를 공유하므로 여러 channel에서 동시에 시작하고 끝난다. Channel별 loading과 hold anchor는 다르다. Shock tail은 다음 shock와 겹쳐 합산되고 shift는 누적된다. 한 response group에 서로 다른 family를 동시에 섞지는 않는다. 나머지 channel의 GP/LMC 배경은 그대로다.

## 구현과 데이터 범위

- `src/pfn_ts/synthetic/conditional_v2.py`: SystemMechanism, parameter sampler, reference mechanics, 관측 history probe, production streaming SCM, quiet/evidence audit.
- `src/pfn_ts/synthetic/conditional_v2_corpus.py`: immutable corpus 위의 adapter, 시스템 재사용, full trajectory 생성, 최종 episode quota, accepted lineage/통계.
- `src/pfn_ts/synthetic/conditional_v2_validation.py`: 별도 natural/stratified fixed panel과 evidence별 오류.
- `runner.py`, `config.py`, `validation.py`: opt-in dispatch와 checkpoint 통계 저장·재개 연결.
- `scripts/run_conditional_events_v2.py`: 하나의 mode만 실행하는 launcher.

시스템 identity는 corpus digest, regime, system index, visible channel 집합이다. Theta는 이 범위에서 고정이다. 같은 시스템에서 여러 독립 base trajectory를 사용할 수 있다. Channel subset이 달라지면 별도 시스템이다. 현재 데이터의 latent LMC loading을 알고 있다고 가정하지 않는다.

기본적으로 시스템당 base member 4개를 묶고 시스템을 적어도 256개 둔다. **전체 base trajectory가 포함되도록** 실제 시스템 수는 `max(256, ceil(N/4))`로 늘어난다. 작은 bank에서는 base가 여러 시스템에 재사용될 수 있다. Cache 크기는 RAM 제한이며 corpus row cap이 아니다. 기존 exhaustive sampler의 exposure는 요청된 source window를 뜻하고 실제 accepted base/crop은 별도 기록한다.

Scale은 시스템의 canonical base 처음 64 tick으로 한 번만 calibration한다. 다른 trajectory/crop에서 다시 추정하지 않는다. Driver scale과 channel reference scale의 numerical floor는 .1이다. Suppression center는 generator-defined constant zero다. 기본 320 tick burn-in 후 crop하며, T < burnin+L+H이면 명확히 실패한다. 기존 T=1024에서 L=96/192/336/512, H=96을 그대로 쓸 수 있다.

기존 generator가 이미 가진 process/white 성분은 base에 남는다. 기존 multiplicative observation perturbation은 `base * Normal(0, noise)` residual을 한 번 만들어 suppression 뒤에 더한다. Driver의 EMA도 같은 noisy driver 관측을 읽는다. Hold는 그 noise가 적용된 실제 이전 관측을 복사한다. 원본 GP의 white 성분까지 observation noise라고 주장하지 않는다.

`advance_system(next_base, system, observation_noise, state)`는 r/w/phase, delay queues, shock/shift state, 마지막 noisy 관측을 이어간다. 예정 onset/release는 T나 H 밖이어도 저장한다. 이는 **주어진 다음 base chunk에 대한 SCM continuation**이며, 저장된 GP/LMC bank 밖의 새 GP를 자동 연장하는 기능은 아니다.

## 최종 episode quota와 진단

`global_hold`가 꺼진 기본 v2는 각 base regime마다 accepted episode 20개 단위의 shuffled cycle을 사용한다: clean 10, shock 3, shift 2, suppression 3, hold 2. Cycle 중간에 중단한 짧은 표본은 정확한 비율과 차이 날 수 있다. Accepted 뒤에만 cursor를 진행하고 checkpoint에 저장하므로 중단·재개가 같은 선택을 재현한다.

먼저 시스템과 전체 trajectory를 생성하고, burn-in 이후 uniform crop의 미래를 판정한다. 원하는 stratum이 아니면 같은 regime의 **다른 proposal**을 시도한다. 특정 system index를 명시하면 그 시스템의 Theta를 바꾸지 않는다. 기본 256회 내에 quota를 채우지 못하면 shortage와 proposed parameters를 포함한 오류로 끝난다. 이벤트 삭제, family 변경, onset 이동, duration 축소 fallback은 없다. Evidence 부족은 rejection 조건이 아니다.

Quiet 정의는 다음과 같다.

- Shock: 미래 onset이 없고 모든 affected channel의 residual tail이 fixed system scale의 1% 이하다. Tail 자체를 자르지 않는다.
- Shift: 미래 onset이 없고 offset이 context 마지막 값과 같다. 과거의 영구 shift는 허용한다.
- Suppression/hold: 미래 active gate가 없고 release transition도 없다. 첫 query tick의 release도 active로 분류한다.

기본 v2에서 clean의 underlying family도 active mixture(.3/.2/.3/.2)를 따라 뽑는다. Quota acceptance가 parameter/base 분포를 바꿀 수 있으므로 L/H/C·regime·sampling pool별 proposed/accepted tau, beta, delay, thresholds, duration, onset 상대 위치의 count/sum/sum_squared/min/max, parameter-cell histogram, family/activity/evidence count, 시스템 reuse를 기록한다. Natural candidate pool은 별도로 남긴다.

Audit은 실제 context 안의 normal excitation/SNR, 과거 family witness, 완료 gate 수와 load/duration 다양성, near-miss, reset, source visibility, hidden initial state, cold start, pending event, left/right censoring을 저장한다. SNR과 near-miss는 **oracle structural audit**이다. GP 관측만으로 규칙이 식별되었다는 뜻이 아니다. 일반 GP 사례는 `structural_only` 또는 `ambiguous`이고 `controlled_observation_verified`로 승격하지 않는다. Metadata는 모델 input에 들어가지 않는다.

Train/validation은 별도 corpus/seed다. 추가로 log-tau 4칸 × delay 4칸 checkerboard에서 train은 even parity, validation은 odd parity를 사용한다. Marginal tau/delay 범위는 둘 다 유지하고 조합을 분리한다. 연속 값이 우연히 달랐다는 이유로 조합 holdout이라고 부르지 않는다. Bank API에서 `split=familiar`를 명시하면 별도 validation background에 train의 조합 셀을 사용한 진단도 가능하다. 기본 runner validation은 holdout이며 familiar 진단을 자동 실행하지 않는다.

## Global hold opt-in과 prior-stage 재개

기본 `conditional_v2.yaml`에는 global hold가 없다. `conditional_events.global_hold.enabled`를 명시적으로 켜면 다섯 번째 family인 `global_observed_hold`를 추가한다. 기본 duration은 양 끝을 포함한 정수 Uniform[4,64] step이고, 시작 가능한 tick의 `onset_probability` 기본값은 `1/128`이다. 모든 **현재 visible channel**이 동시에 noise까지 포함한 직전 실제 관측 벡터를 유지하므로 driver/sentinel도 정지한다. 배경 과정은 계속 진행하며 release tick에는 그 시점의 정상 관측으로 돌아온다. 시작에는 trigger나 driver 조건이 없고, release tick에 즉시 재시작하지 않는다.

혼합 실험에서 이 opt-in을 켜면 clean 50%와 shock/shift/suppression/observed hold/global hold **각 10%**의 quota를 사용한다. 20개 accepted episode의 완전한 cycle은 10/2/2/2/2/2이며, clean의 underlying family는 다섯 family 중 각 20%로 선택한다. `family`를 고정한 별도 진단은 clean 50%/선택 family 50%를 사용한다. Global hold는 무작위 측정 중단에 대한 실험이며, 관측 원인으로 onset·release를 식별하는 다른 conditional event의 timing 진단과 구분한다.

바로 선택할 수 있는 [conditional_v2_global_hold_shape_mse.yaml](conditional_v2_global_hold_shape_mse.yaml)은 기존 길이·채널 혼합과 normalized MSE를 상속하고, global hold를 처음부터 켠 새 run을 50,000 update까지 학습하는 설정이다. 기존 run과 다른 output root를 사용한다. 사용자 설정이 필요하면 아래처럼 별도 `configs/conditional_events/my_global_hold.yaml`을 만들 수도 있다.

```yaml
includes:
  - conditional_v2.yaml
conditional_events:
  global_hold:
    enabled: true
    duration_range: [4, 64]
    onset_probability: 0.0078125  # 1/128
```

`global_hold`를 생략하거나 `enabled: false`로 두면 정규화 과정에서 확장 설정을 제거해 기존 v2 identity와 기본 비율을 유지한다. 이미 학습한 checkpoint에 이 확장을 넣는 것은 일반 `--resume`의 config 변경으로 처리하지 않는다. `src/pfn_ts/synthetic/prior_stage.py`는 별도 설정 키나 CLI flag가 아니라 이 전환을 검증하는 모듈이다. `prepare_global_hold_stage(...)`는 기본 mixed/stratified v2에서 위 기본 global hold 설정으로의 전환만 허용하고 model·optimizer·scheduler·global update·RNG·source sampler를 보존한다. Stage event 통계·quota cursor·checkpoint selection은 새로 시작하며, 새 immutable validation panel로 같은 가중치를 검증한 뒤 다음 update를 허용한다. 기존 checkpoint와 panel은 전환 전에 별도로 보존해야 한다.

## 실행 명령

모든 명령은 클론한 `pfn_ts_lab` 저장소 루트에서 실행한다. Launcher는 CPU affinity와 numerical thread를 1개로 제한한다. `--device`를 생략하면 실행 직전 `nvidia-smi`를 읽고 free >=38000 MiB, used <=1024 MiB, utilization <=5%인 GPU 하나를 선택한다. 없으면 시작하지 않는다. GPU 예약이나 여러 실험 일괄 제출은 하지 않는다. 아래 예시는 사용자가 허용된 GPU를 직접 선택하도록 `cuda:4`를 명시한다.

```bash
# 클론한 pfn_ts_lab 저장소 루트에서 실행한다.
conda activate pfn-ts
export PYTHONNOUSERSITE=1
DEVICE=cuda:4  # 실행 전 사용 가능한 GPU인지 확인하고 변경한다.

# 설정 확인 / 실제 corpus의 bounded preflight
python scripts/run_conditional_events_v2.py --stage inspect --mode conditional_v2
python scripts/run_conditional_events_v2.py --stage preflight --mode conditional_v2 --num-trajectories 50

# 저장소에 포함된 global hold 설정 확인. 기본 v2 실험 경로와 분리한다.
python scripts/run_conditional_events_v2.py --stage inspect --mode conditional_v2 \
  --config configs/conditional_events/conditional_v2_global_hold_shape_mse.yaml \
  --profile full --output-root runs/conditional_events_global_hold

# 정식 학습 대신 2-update smoke. 한 mode만 실행한다.
python scripts/run_conditional_events_v2.py --stage smoke --mode conditional_v2 --device "$DEVICE"

# 선택한 실험의 1000-update proxy 학습.
python scripts/run_conditional_events_v2.py --stage train --profile proxy --mode conditional_v2 --device "$DEVICE"

# 동일 profile/mode/seed/budget으로 재개
python scripts/run_conditional_events_v2.py --stage train --profile proxy --mode conditional_v2 --device "$DEVICE" --resume runs/conditional_events/conditional_v2/proxy/conditional_v2/seed_0/last.pt

# 공통 synthetic panel 검증 / 실제 ETTh test, event overlay 없음
python scripts/run_conditional_events_v2.py --stage validate --profile proxy --mode conditional_v2 --device "$DEVICE"
python scripts/run_conditional_events_v2.py --stage evaluate --profile proxy --mode conditional_v2 --device "$DEVICE" --datasets ETTh1 ETTh2 --context-len 96 --pred-len 96 --stride 96
```

`--mode`에는 `off`, `legacy_random`, `conditional_v1`, `parameter_randomization_only`, `conditional_v2`가 있다. Off/legacy는 원래 CorpusBank, v1은 기존 conditional adapter를 사용한다. 새 launcher에서 실행한 모든 mode는 공통 v2 held-out validation panel로 checkpoint를 선택한다. 기존 v1 launcher의 validation 경로는 유지한다.

`parameter_randomization_only`는 **v2 clock/recurrent renderer를 유지하고 normal carrier만 끄는** 제한된 ablation이다. V1의 단일-event 필터까지 유지한 순수 parameter-only 대조군으로 해석하면 안 된다. V2와 이 ablation은 시스템 파라미터, base, 관측 noise와 quota 선택을 공유한다. 이 둘의 비교는 carrier 효과를 분리한다.

`--profile full`은 선택한 설정의 update budget을 유지하며 별도 namespace에 저장한다. 기본 `conditional_v2.yaml`은 1,000,000 updates, `conditional_v2_global_hold_shape_mse.yaml`은 50,000 updates다. Proxy를 full로 바꿔 같은 run을 재개하지 않는다. 긴 full run을 시간 제한으로 나누려면 처음부터 full profile을 선택하고 `--max-runtime-hours`를 사용한다. 명시적인 GPU 지정은 예를 들어 `--device cuda:4`, CPU는 `--cpu-core 1`이다. 현재 점유 상태를 다시 확인한 뒤 정한다.

## 검증과 남은 실험 범위

`scripts/reference_conditional_v2.py`는 문서 section 15의 원문 reference를 추출한 것이다. 실행 시 CPU를 제한한다.

```bash
taskset -c 0 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/reference_conditional_v2.py
python scripts/check_conditional_v2_pairs.py
python scripts/check_conditional_v2_gpu.py --device "$DEVICE"
```

결과는 `artifacts/conditional_v2_reference.json`, `conditional_v2_pairs.json/.png`, `conditional_v2_preflight.json`, `conditional_v2_validation_preflight.json`, `conditional_v2_gpu_smoke.json`, `conditional_v2_regression.log`, `conditional_v2_focused.log`에 있다. 제어된 probe는 관측 driver/sentinel history만 받고 unknown offset/loading을 fit한다. Known role, noiseless constant background, zero initial state 범위에 한정된다. Threshold landmark witness는 과거 observed load/duration/ARMED near-miss로 compatible interval을 계산하며 raw noisy landmark detector를 제공하지 않는다.

검증은 reference 대비 production, 전체/직렬화 chunk 생성 일치, 반복 shock/누적 shift, clock 재무장, noise 순서/exact hold, 첫 query release, L96/L512 경계, 같은 history·다른 family future의 ambiguity, 공통 validation, 실제 trainer의 2-update CPU debug 비교와 정확한 중단·재개, CLI smoke/guard를 포함한다. GPU는 실제 frozen LimiX로 family당 1 update의 기능 검사를 수행한다.

위 기록은 초기 구현 시점의 기능 검증 범위다. CPU debug backbone의 짧은 비교와 GPU gradient smoke로 V1/parameter-only/v2의 예측 성능 우열을 판단하지 않는다. 이 문서는 이후 학습이나 실제 ETTh 정확도 결과를 추가하지 않는다.
