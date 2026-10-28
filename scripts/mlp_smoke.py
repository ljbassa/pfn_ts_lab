#!/usr/bin/env python
"""Train a multi-output linear/MLP head on small, explicitly labelled CPU fixtures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def _make_corpus(out, purpose, seed):
    import numpy as np
    import pyarrow as pa
    from pyarrow import ipc
    from pfn_ts.synthetic.corpus import import_arrow

    rng = np.random.default_rng(seed)
    channels, length = 20, 16
    paths = []
    for family, rows, width in [('correlated', 2, channels * length),
                                ('independent', channels + 1, length)]:
        path = out / 'raw' / f'{purpose}_{family}.arrow'
        table = pa.table({'target': rng.normal(size=(rows, width)).astype(np.float32).tolist()})
        with pa.OSFile(str(path), 'wb') as sink:
            with ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
        paths.append(path)
    destination = out / f'{purpose}_corpus'
    import_arrow([paths[0]], [paths[1]], destination, origin='test_fixture',
                 namespace=f'mlp_smoke_{purpose}_seed{seed}', purpose=purpose,
                 recipe={'fixture': True, 'seed': seed}, length=length,
                 channels=channels, smoke=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path,
                        help='New output directory containing corpora and a run/ subdirectory')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-updates', type=int, default=3)
    parser.add_argument('--hidden-dims', type=int, nargs='*', default=[],
                        help='Hidden widths, e.g. --hidden-dims 32 32; default [] is a single linear layer')
    args = parser.parse_args(argv)
    if args.max_updates < 1 or any(width < 1 for width in args.hidden_dims):
        parser.error('max-updates and hidden widths must be positive')

    import torch
    from pfn_ts.synthetic.config import load_config, validate_config
    from pfn_ts.synthetic.runner import train

    # Small CPU fixtures are faster and reproducible with one Torch worker.
    torch.set_num_threads(1)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'raw').mkdir()
    config = load_config(ROOT / 'configs/experiment/synthetic_mlp_smoke.yaml')
    config['data']['train_corpus'] = str(_make_corpus(out, 'train', 187))
    config['data']['validation_corpus'] = str(_make_corpus(out, 'validation', 891))
    config['run'].update(device=args.device, output_dir=str(out / 'run'))
    config['training']['max_updates'] = args.max_updates
    config['backbone']['mlp_hidden_dims'] = args.hidden_dims
    validate_config(config)
    result = train(config, out / 'run')
    print(json.dumps({'run': str(result), 'checkpoint': str(result / 'last.pt'),
                      'debug_smoke': True, 'hidden_dims': args.hidden_dims}, indent=2))
    return result


if __name__ == '__main__':
    main()
