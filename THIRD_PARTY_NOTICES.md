# Third-party assets and execution notes

Original project scaffolding is supplied under the accompanying MIT license. This does NOT change the licenses of external pretrained models, their derivatives, external code or datasets.

- LimiX source and LimiX-16M pretrained weights are downloaded from official owners, not redistributed in this ZIP. Review the source license at the selected full commit and the weight LICENSE.txt before using them. The setup requires an explicit acceptance flag. It does not interpret every publication/derivative-distribution obligation for you.
- Causilo 1.5 uses [Apache-2.0 code](https://github.com/nums-ai/causilo) and separate [Nums AI Model License terms](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE) for the weights. Review restrictions on commercial use, hosted services and redistribution before use. This repository does not include the model weights.
- ETTh1 is downloaded from the official ETDataset repository; preserve attribution and review the dataset repository terms.
- PyTorch and other environment packages retain their own licenses.
- The SDPA compatibility code is an original interface implementation based on standard attention operations. It is NOT the FlashAttention library, is not represented as its performance equivalent, and does not silently approximate unsupported features.
- Partial/full fine-tuning checkpoints may contain modified pretrained weights. Do not assume this project's MIT license grants permission to redistribute those weights under MIT.

All official source links are in docs/SOURCES.md. Exact installed code/checkpoint hashes are written by setup. The project is a research implementation, not an official Prior Labs / Stable AI / LimiX release.
