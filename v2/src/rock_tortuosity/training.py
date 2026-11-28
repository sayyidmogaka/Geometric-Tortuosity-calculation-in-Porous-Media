"""Seeded synthetic proof-of-pipeline training, with specimen-group holdouts."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from .core import estimate
from .ml import TortuosityCNN, loss
from .benchmarking import measure


def synthetic_dataset(ndim, count=256, size=20, seed=42):
    if ndim not in (1, 2, 3) or count < 20 or size < 4:
        raise ValueError('Expected ndim=1..3, at least 20 specimens and size>=4')
    rng = np.random.default_rng(seed)
    masks, axes, percolates, taus = [], [], [], []
    shape = (size,) * ndim
    for i in range(count):
        field = gaussian_filter(rng.normal(size=shape), rng.uniform(.4, 1.5))
        a = field > np.quantile(field, rng.uniform(.12, .65))
        axis = int(rng.integers(ndim))
        # A mixed connectivity population, independent groups per random field.
        if i % 5 == 0:
            selector = [slice(None)] * ndim; selector[axis] = size // 2
            a[tuple(selector)] = False
        elif i % 5 == 1:
            selector = [size // 2] * ndim; selector[axis] = slice(None)
            a[tuple(selector)] = True
        r = estimate(a, axis, method='scipy')
        masks.append(a); axes.append(axis); percolates.append(r['percolates'])
        taus.append(r['tortuosity_min'] if r['percolates'] else 1.)
    return dict(masks=np.array(masks), axes=np.array(axes), percolates=np.array(percolates),
                tau=np.array(taus), groups=np.arange(count))


def group_split(groups, seed=42):
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(np.unique(groups)) < 7:
        raise ValueError('At least seven independent specimen groups are required')
    unique = np.unique(groups).copy(); np.random.default_rng(seed).shuffle(unique)
    train, val = int(.7 * len(unique)), int(.85 * len(unique))
    return [np.flatnonzero(np.isin(groups, x)) for x in (unique[:train], unique[train:val], unique[val:])]


def metrics(pred, y, tau):
    probs = torch.sigmoid(pred['percolation_logit']).detach().cpu().numpy()
    guess = probs >= .5; y = np.asarray(y, bool)
    tp = int(np.sum(guess & y)); fp = int(np.sum(guess & ~y)); fn = int(np.sum(~guess & y))
    error = pred['tortuosity'].detach().cpu().numpy()[y] - np.asarray(tau)[y]
    return dict(connectivity_accuracy=float(np.mean(guess == y)),
        connectivity_f1=float(2*tp / max(1, 2*tp+fp+fn)),
        tau_mae=float(np.abs(error).mean()) if error.size else None,
        tau_rmse=float(np.sqrt((error**2).mean())) if error.size else None,
        regression_evaluated_on='all truly percolating test samples',
        percolating_count=int(y.sum()), specimen_count=len(y))


def train(output, ndim=2, count=256, size=20, epochs=25, seed=42, dataset=None):
    if epochs < 1:
        raise ValueError('epochs must be positive')
    torch.manual_seed(seed); torch.set_num_threads(2)
    data = synthetic_dataset(ndim, count, size, seed) if dataset is None else dataset
    if dataset is not None:
        masks = np.asarray(data['masks'])
        n = len(masks)
        if masks.ndim != ndim + 1 or not np.all((masks == 0) | (masks == 1)):
            raise ValueError('Dataset masks must be binary with a specimen dimension followed by spatial axes')
        if any(np.asarray(data[k]).shape != (n,) for k in ('axes','percolates','tau','groups')):
            raise ValueError('Dataset axes, percolates, tau and groups must have one entry per specimen')
        if not np.issubdtype(np.asarray(data['axes']).dtype, np.integer) or np.any((data['axes'] < 0) | (data['axes'] >= ndim)):
            raise ValueError('Dataset axes must be valid integers')
        connected = np.asarray(data['percolates'], bool)
        if not np.all(np.isfinite(data['tau'][connected]) & (data['tau'][connected] >= 1)):
            raise ValueError('Connected numerical labels must be finite tortuosities >= 1')
    train_ids, val_ids, test_ids = group_split(data['groups'], seed)
    for a, b in ((train_ids, val_ids), (train_ids, test_ids), (val_ids, test_ids)):
        assert not set(data['groups'][a]) & set(data['groups'][b])
    x = torch.tensor(data['masks'][:, None], dtype=torch.float32)
    axis = torch.nn.functional.one_hot(torch.tensor(data['axes']), ndim).float()
    y = torch.tensor(data['percolates'], dtype=torch.float32)
    tau = torch.tensor(data['tau'], dtype=torch.float32)
    model = TortuosityCNN(ndim); optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    history = []; best = float('inf'); best_weights = None
    rng = np.random.default_rng(seed)
    def fit():
        nonlocal best, best_weights
        for epoch in range(epochs):
            model.train(); batch_loss = []
            for ids in np.array_split(rng.permutation(train_ids), max(1, (len(train_ids)+15)//16)):
                optimizer.zero_grad(); value = loss(model(x[ids], axis[ids]), y[ids], tau[ids])
                value.backward(); optimizer.step(); batch_loss.append(float(value.detach()))
            model.eval()
            with torch.no_grad():
                validation = float(loss(model(x[val_ids], axis[val_ids]), y[val_ids], tau[val_ids]))
            history.append(dict(epoch=epoch+1, train_loss=float(np.mean(batch_loss)), validation_loss=validation))
            if validation < best:
                best = validation
                best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    _, costs = measure(fit)
    model.load_state_dict(best_weights); model.eval()
    with torch.no_grad():
        prediction, inference = measure(lambda: model(x[test_ids], axis[test_ids]))
        scores = metrics(prediction, data['percolates'][test_ids], data['tau'][test_ids])
    # Constant training-set baseline makes a weak model visible.
    connected = data['tau'][train_ids][data['percolates'][train_ids]]
    constant = float(connected.mean()) if connected.size else 1.
    actual = data['tau'][test_ids][data['percolates'][test_ids]]
    baseline = float(np.abs(actual-constant).mean()) if actual.size else None
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    report = dict(scope='synthetic_pipeline_validation' if dataset is None else 'provided_specimen_groups',
        ndim=ndim, size=size, seed=seed, epochs=epochs, label='face_graph_tortuosity_min',
        spacing='isotropic only', test=scores, constant_tau_baseline_mae=baseline,
        training_cost=costs, batch_inference_cost=inference,
        per_sample_batch_latency_seconds=inference['wall_seconds']/len(test_ids),
        splits={name: data['groups'][ids].tolist() for name, ids in zip(['train','validation','test'], [train_ids,val_ids,test_ids])},
        history=history, deployment_validated=False,
        limitation='No independent real-rock validation, uncertainty calibration or lithology holdout.')
    torch.save(dict(state_dict=model.state_dict(), ndim=ndim, size=size, report=report), output/'model.pt')
    np.savez_compressed(output/'dataset.npz', **data)
    (output/'metrics.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--ndim', type=int, default=2)
    p.add_argument('--count', type=int, default=256); p.add_argument('--size', type=int, default=20)
    p.add_argument('--epochs', type=int, default=25); p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(); r = train(**vars(args))
    print(json.dumps({k:v for k,v in r.items() if k not in ('history','splits')}, indent=2))


if __name__ == '__main__':
    main()
