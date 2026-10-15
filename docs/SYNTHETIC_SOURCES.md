# Sources and provenance

This document records the previous continuation pilot source. The implementation now lives in `src/pfn_ts/synthetic/legacy/`; the canonical C160 synthetic-only source audit is [TIMEPFN_OFFICIAL_SOURCE.md](TIMEPFN_OFFICIAL_SOURCE.md).

- TimePFN paper (Algorithm 1, section3; Appendix E): https://arxiv.org/abs/2502.16294
- TimePFN repository: https://github.com/egetaga/TimePFN
- Public KernelSynth file: https://raw.githubusercontent.com/egetaga/TimePFN/main/synthetic_data_generation/kernel-synth.py
- Official loader/schema: https://raw.githubusercontent.com/egetaga/TimePFN/main/data_provider/data_loader.py
- Official environment (do NOT install wholesale into the working PFN environment): https://raw.githubusercontent.com/egetaga/TimePFN/main/requirements.txt
- Chronos: https://github.com/amazon-science/chronos-forecasting
- DynLMC, optional future prior: https://arxiv.org/abs/2604.05064

The compatibility `src/pfn_ts/synthetic/legacy/bank.py` independently implements kernel covariance formulas and the LMC mixing idea.
It is not a copy of the original LMC generator, and is explicitly marked `exact_timepfn_reproduction=false`.
The bank parameter list is based on the public KernelSynth file credited there to Amazon (Apache-2.0).
TimePFN repository license is MIT, copyright (c)2024 Ege Onur Taga. No official source or weights are bundled.
Original code/weight licenses still apply if the user obtains those artifacts.

The data adapter and runner use the existing user project API read from the two attached project archives.
The original add-on did not overwrite base files. The subsequent package consolidation made the C160 implementation canonical under `synthetic/` and retained the continuation implementation under `synthetic/legacy/`.
