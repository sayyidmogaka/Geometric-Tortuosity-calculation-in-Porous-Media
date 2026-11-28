"""Evaluate saved CNNs against numerical solvers on the same held-out inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .core import estimate
from .ml import TortuosityCNN
from .training import metrics
from .benchmarking import measure


def evaluate(directory):
    directory=Path(directory)
    saved=torch.load(directory/'model.pt', map_location='cpu', weights_only=True)
    data=np.load(directory/'dataset.npz', allow_pickle=False)
    report=json.loads((directory/'metrics.json').read_text())
    ids=np.flatnonzero(np.isin(data['groups'],report['splits']['test']))
    torch.set_num_threads(2)
    model=TortuosityCNN(saved['ndim']);model.load_state_dict(saved['state_dict']);model.eval()
    x=torch.tensor(data['masks'][ids,None],dtype=torch.float32)
    axes=torch.nn.functional.one_hot(torch.tensor(data['axes'][ids]),saved['ndim']).float()
    # Warm up both libraries; timings below exclude model loading and JIT.
    estimate(data['masks'][ids[0]],int(data['axes'][ids[0]]),method='scipy')
    with torch.no_grad():
        model(x[:1],axes[:1])
        pred,batch=measure(lambda:model(x,axes))
        _,single=measure(lambda:[model(x[k:k+1],axes[k:k+1]) for k in range(len(ids))])
    results,numerical=measure(lambda:[estimate(data['masks'][k],int(data['axes'][k]),method='scipy') for k in ids])
    exact=all(r['percolates']==bool(data['percolates'][k]) and
              (not r['percolates'] or np.isclose(r['tortuosity_min'],data['tau'][k])) for r,k in zip(results,ids))
    comparison=dict(scope='same held-out synthetic inputs', specimen_count=len(ids),
        numerical_backend='scipy', numerical_agrees_with_saved_labels=exact,
        numerical_cost=numerical, cnn_batch_cost=batch, cnn_individual_calls_cost=single,
        cnn_test=metrics(pred,data['percolates'][ids],data['tau'][ids]),
        numerical_per_sample_seconds=numerical['wall_seconds']/len(ids),
        cnn_individual_per_sample_seconds=single['wall_seconds']/len(ids),
        note='Warm CPU library timings, two torch threads. Sampled RSS includes libraries. No GPU, energy or monetary measurements.')
    (directory/'comparison.json').write_text(json.dumps(comparison,indent=2))
    return comparison


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    print(json.dumps(evaluate(p.parse_args().directory),indent=2))
