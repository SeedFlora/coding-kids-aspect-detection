"""Paired cluster bootstrap (duplicate-family and branch-stratified) for LOPO contrasts."""
from __future__ import annotations

import numpy as np
from .core import confusion


def contrast_bootstrap(predictions: dict, rows_by_id: dict, cfg: dict, unit: str = "duplicate_family") -> dict:
    a = cfg["primary_contrast"]["a"]
    b = cfg["primary_contrast"]["b"]
    providers = sorted(predictions[a])
    provider_counts = []
    global_groups = sorted({rows_by_id[rid][unit] for p in providers for rid in predictions[a][p]})
    global_index = {g: i for i, g in enumerate(global_groups)}
    global_arr = np.zeros((len(global_groups), len(providers), 2, 3), dtype=float)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    estimates = []
    point = []

    for pi, provider in enumerate(providers):
        aa = predictions[a][provider]
        bb = predictions[b][provider]
        assert list(aa) == list(bb), f"Mismatched review IDs for provider {provider}"
        groups: dict[str, list[str]] = {}
        for rid in aa:
            groups.setdefault(rows_by_id[rid][unit], []).append(rid)
        arr = []
        for group, rids in groups.items():
            vals = []
            for dic in (aa, bb):
                yy = np.array([dic[r]["gold"] for r in rids])
                pp = np.array([dic[r]["predictions"] for r in rids])
                vals.append(confusion(yy, pp).sum(0)[:3])
            arr.append(vals)
            global_arr[global_index[group], pi] = vals
        arr = np.asarray(arr, dtype=float)
        totals = arr.sum(0)
        f = lambda counts: np.divide(
            2 * counts[..., 0],
            2 * counts[..., 0] + counts[..., 1] + counts[..., 2],
            out=np.zeros_like(counts[..., 0]),
            where=(2 * counts[..., 0] + counts[..., 1] + counts[..., 2]) != 0,
        )
        point.append(float(f(totals)[1] - f(totals)[0]))
        picks = rng.integers(0, len(arr), size=(cfg["bootstrap_replicates"], len(arr)))
        boot = f(arr[picks].sum(1))
        provider_counts.append(
            dict(
                provider=provider,
                clusters=len(arr),
                n=len(aa),
                a_point=float(f(totals)[0]),
                b_point=float(f(totals)[1]),
                a_95_ci=np.quantile(boot[:, 0], [0.025, 0.975]).tolist(),
                b_95_ci=np.quantile(boot[:, 1], [0.025, 0.975]).tolist(),
            )
        )
        estimates.append(boot[:, 1] - boot[:, 0])

    zero_provider_draws = 0
    if unit == "duplicate_family":
        weights = rng.multinomial(
            len(global_groups),
            np.full(len(global_groups), 1 / len(global_groups)),
            size=cfg["bootstrap_replicates"],
        )
        counts = np.einsum("rg,gpmc->rpmc", weights, global_arr, optimize=True)
        denom = 2 * counts[..., 0] + counts[..., 1] + counts[..., 2]
        values = np.divide(2 * counts[..., 0], denom, out=np.zeros_like(denom), where=denom != 0)
        zero_provider_draws = int(np.any(counts.sum((2, 3)) == 0, axis=1).sum())
        draws = (values[:, :, 1] - values[:, :, 0]).mean(1)
        for pi, item in enumerate(provider_counts):
            item["a_95_ci"] = np.quantile(values[:, pi, 0], [0.025, 0.975]).tolist()
            item["b_95_ci"] = np.quantile(values[:, pi, 1], [0.025, 0.975]).tolist()
    else:
        draws = np.mean(estimates, axis=0)

    return dict(
        contrast=f"{b} minus {a}",
        estimand="equal-provider mean test micro-F1 difference, conditional on observed providers",
        resampling_unit=unit,
        replicates=cfg["bootstrap_replicates"],
        seed=cfg["bootstrap_seed"],
        global_clusters=len(global_groups),
        zero_provider_draws=zero_provider_draws,
        point_estimate=float(np.mean(point)),
        percentile_95_ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        provider_cluster_counts=provider_counts,
    )
