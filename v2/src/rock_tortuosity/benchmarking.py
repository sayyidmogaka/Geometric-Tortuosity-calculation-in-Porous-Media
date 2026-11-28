"""Per-run CPU, wall-time and sampled process RSS (native allocations included)."""
import argparse
import json
import platform
import threading
import time
from pathlib import Path
import numpy as np
import psutil
from .core import estimate, estimate_axes


def measure(fn):
    proc = psutil.Process(); before = proc.memory_info().rss
    peak = [before]; stop = threading.Event()
    def sample():
        while not stop.wait(.005):
            peak[0] = max(peak[0], proc.memory_info().rss)
    monitor = threading.Thread(target=sample, daemon=True); monitor.start()
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        result = fn()
    finally:
        wall = time.perf_counter() - wall; cpu = time.process_time() - cpu
        peak[0] = max(peak[0], proc.memory_info().rss)
        stop.set(); monitor.join()
    return result, dict(wall_seconds=wall, cpu_seconds=cpu, baseline_rss_bytes=before,
        sampled_peak_rss_bytes=peak[0], sampled_rss_increase_bytes=max(0, peak[0]-before),
        rss_sampling_interval_seconds=.005)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mask', type=Path); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--methods', nargs='+', default=['bfs', 'dijkstra', 'dilation', 'scipy', 'numba', 'fmm'])
    p.add_argument('--crop', type=int, default=32); p.add_argument('--axis', type=int, default=0)
    p.add_argument('--repeats', type=int, default=3); p.add_argument('--hourly-cost', type=float)
    args = p.parse_args()
    if args.repeats < 1 or args.crop < 2:
        p.error('repeats must be positive and crop at least 2')
    a = np.load(args.mask, allow_pickle=False)
    a = a[tuple(slice(0, min(args.crop, n)) for n in a.shape)]
    baseline = estimate(a, args.axis, method='dijkstra')
    rows = []
    for method in args.methods:
        for phase, repeat in [('cold', 0)] + [('warm', k) for k in range(args.repeats)]:
            try:
                result, stats = measure(lambda: estimate(a, args.axis, method=method))
                diff = None if result['tortuosity_mean'] is None or baseline['tortuosity_mean'] is None else result['tortuosity_mean']-baseline['tortuosity_mean']
                row = dict(method=method, phase=phase, repeat=repeat, result=result, **stats,
                    percolation_matches_graph=result['percolates']==baseline['percolates'],
                    mean_difference_from_face_graph=diff,
                    comparison_kind='same_metric_accuracy' if result['metric']=='face_graph' else 'different_metric_comparison')
                if args.hourly_cost is not None:
                    row['estimated_rental_cost'] = stats['wall_seconds']/3600*args.hourly_cost
                    row['hourly_cost_assumption'] = args.hourly_cost
                rows.append(row)
            except (RuntimeError, ImportError) as e:
                rows.append(dict(method=method, status='unavailable', reason=str(e))); break
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(environment=dict(python=platform.python_version(),
            platform=platform.platform(), cpu=platform.processor(), logical_cpus=psutil.cpu_count()),
            input=str(args.mask), crop_shape=list(a.shape), axis=args.axis,
            note='In-process samples; cold includes lazy imports/JIT. Peak RSS is sampled, not an exact high-water mark. No energy or billing measured.',
            baseline=baseline, runs=rows), indent=2))
    print(f'Saved {len(rows)} benchmark runs to {args.output}')


if __name__ == '__main__':
    main()
