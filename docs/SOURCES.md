# 공식 구현 참고 출처

이 프로젝트의 original scaffold는 새로 작성했습니다. PFN 구현과 ETTh1은 아래 공식 출처에서 별도로 받습니다. 코드 revision과 실제 asset hashes는 bootstrap/data download manifest에 남습니다. 이 문서의 `main` 링크는 설명 참고용이며 실행 시 자동 갱신하지 않습니다.

- [S1] LimiX official repository: https://github.com/limix-ldm-ai/LimiX
  - core: https://github.com/limix-ldm-ai/LimiX/blob/main/model/v1_0/transformer.py
  - loader: https://github.com/limix-ldm-ai/LimiX/blob/main/model/v1_0/loading.py
  - reviewed official code starting point: https://github.com/limix-ldm-ai/LimiX/commit/516bf39
  - official 16M weights: https://huggingface.co/stable-ai/LimiX-16M/blob/main/LimiX-16M.ckpt
  - weight license: https://huggingface.co/stable-ai/LimiX-16M/blob/main/LICENSE.txt
  - checkpoint SHA256: `ee6d6ae865821ca790a40a0199d09a662f4509da5e4c26535809432e599e7a52`
  - native predictor is inference-oriented: https://github.com/limix-ldm-ai/LimiX/blob/main/inference/v1_0/predictor.py
- [S2] ETT official data: https://github.com/zhouhaoyi/ETDataset
  - ETTh1: https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv
  - ETT-hour split reference: https://github.com/zhouhaoyi/Informer2020/blob/main/data/data_loader.py
- [S3] PyTorch autograd semantics: https://docs.pytorch.org/docs/stable/notes/autograd.html
  - activation checkpointing: https://docs.pytorch.org/docs/stable/checkpoint.html
  - SDPA: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- [S4] Official PyTorch wheel/version installation commands: https://pytorch.org/get-started/previous-versions/

No ETTh1 rows or pretrained weights are redistributed in the original source ZIP. The engineering unit-test fixture is generated locally and clearly marked `debug_only`.
