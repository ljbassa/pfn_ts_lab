# 실행 검증 기록

이 파일은 프로젝트 작성 환경에서 실제로 실행한 검사 범위를 구분합니다.

## 실행한 검사

- Python 3.13.5 / PyTorch 2.10.0+cpu / Linux; CUDA device 없음.
- `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`: **25 passed**.
- `python -m compileall -q src scripts tests`: 성공.
- 모든 `scripts/*.sh`에 `bash -n`: 성공.
- `python scripts/offline_demo.py`: 생성된 작은 engineering fixture + 명시적인 debug ridge로 학습/저장/validation roundtrip 성공.
- Resume, 별도 test permission, dataset/checkpoint identity, frozen-state equality, input gradient, variable C/H와 query prefix, attention kernel 수치/gradient가 unit test에 포함됨.

원시 테스트 기록은 `artifacts/verification/pytest.log`, `pytest.xml`, `status.json`에 있습니다. 기본 신규 모듈의 parameter 수는 **64,128개**입니다.

## 이 환경에서 실행하지 못한 검사

- 공식 LimiX-16M checkpoint 다운로드/strict load/native forward/backward
- 실제 ETTh1 다운로드와 training/validation/test
- 추천 Python 3.12 + Torch 2.9.1 CUDA wheel 조합의 설치
- 실제 LimiX partial/full fine-tuning 및 GPU memory/latency

CPU 환경이며 container의 외부 네트워크 다운로드도 사용할 수 없어 위 항목은 수행하지 못했습니다. 따라서 이 배포본이 임의 GPU/드라이버에서 즉시 작동한다고 보증하지 않습니다.

## 사용 환경에서 통과해야 할 통합 검사

1. `bootstrap_limix.py`: checkpoint SHA, 공식 code revision, strict load, genuine native X input gradient, parameter/buffer 불변 및 grad/no-grad forward 일치.
2. `pfn-ts smoke`: 실제 ETTh1 train episode + 새 모듈을 포함한 end-to-end backward.
3. 작은 train episode 반복: 실제 미래 loss가 감소하는지.

실패 시 학습을 중단하고 상세 log를 남깁니다. Debug ridge나 random weights를 실험용 pretrained PFN으로 대체하지 않습니다. Compatible revision을 찾지 못한 경우 `resolution_report.json`과 probe log를 확인해야 하며, 그 실패를 모듈 아이디어의 성능 실패로 해석하면 안 됩니다.

## 수치 해석

이 ZIP에는 ETTh1 성능 수치가 없습니다. Unit-test fixture와 debug ridge 수치는 구현 연결 확인용일 뿐입니다. Frozen LimiX 위에서 모듈이 유효하다는 연구 결론은 실제 B0/B1/B2의 시간순 validation/test 결과 이후에만 내릴 수 있습니다.
