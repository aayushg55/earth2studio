# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score complete ensembles at archived observation locations."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

from ..obs_online import ObservationSettings, _write, standard_regions
from ..online import _finalize_metrics
from .sample import sample, wind_speed_components
from .score import point_regions


def sample_reports(settings, valid, names, values, lat, lon):
    """Sample local members in archive row order."""
    from healda_obs import load_reports

    obs = load_reports(settings.archive, valid, settings.references)
    available = set(names)
    supported = []
    for field in obs.field.unique():
        needed = (
            ("d2m", "sp")
            if field == "q2m"
            else wind_speed_components(field) or (field,)
        )
        if available.issuperset(needed):
            supported.append(field)
    obs = obs.loc[obs.field.isin(supported)].reset_index(drop=True)
    predictions = np.empty((len(obs), len(values)), dtype=np.float64)
    points = obs[["field", "lat", "lon"]]
    for i, member in enumerate(values):
        fields = xr.Dataset(
            {name: (("lat", "lon"), grid) for name, grid in zip(names, member)},
            coords={"lat": lat, "lon": lon},
        )
        predictions[:, i] = sample(fields, points)
    return valid, obs, predictions


def _statistics(obs, predictions, regions, by):
    """Compute additive grid statistics with unit weight per matched report."""
    y = obs["obs"].to_numpy(np.float64)
    x = np.asarray(predictions, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    names, masks = point_regions(regions, obs.lat, obs.lon)
    m = x.shape[1]
    f = x.mean(axis=1)
    terms = {
        "sse_ensmean": (f - y) ** 2,
        "sum_wf": f,
        "sum_wy": y,
        "sum_wf2": f * f,
        "sum_wy2": y * y,
        "sum_wfy": f * y,
    }
    ae = np.abs(x - y[:, None])
    if m > 1:
        terms.update(
            var_ens=x.var(axis=1, ddof=1),
            crps_t1=ae.sum(axis=1),
            crps_t2=np.sort(x, axis=1) @ (2 * np.arange(m) + 1 - m),
        )
    else:
        terms["sae_member"] = ae[:, 0]
    for key, index in obs.groupby(list(by), observed=True).indices.items():
        group = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for region, mask in zip(names, masks):
            rows = index[valid[index] & mask[index]]
            if not len(rows):
                continue
            totals = {name: values[rows].sum() for name, values in terms.items()}
            if m > 1:
                errors = ae[rows]
                totals["sse_member"] = (errors**2).sum(axis=0)
                totals["sae_member"] = errors.sum(axis=0)
            yield dict(group, region=region, w_sum=len(rows), **totals)


def _score(settings, init, valid, obs, x, regions, write_pairs):
    from healda_obs import apply_protocol

    lead = valid - init
    if settings.pairs and len(obs):
        columns = (
            ["model"] if x.shape[1] == 1 else [f"m{i:02d}" for i in range(x.shape[1])]
        )
        reports = obs.drop(
            columns=[
                "terrain",
                "tas_obs",
                "q2m_obs",
                *[f"flag_{r}" for r in settings.references],
            ],
            errors="ignore",
        )
        raw = pd.concat([reports, pd.DataFrame(x, columns=columns)], axis=1)
        raw["init"] = init
        raw["lead"] = int(lead // pd.Timedelta(hours=1))
        write_pairs(raw)
    if len(obs):
        filtered, corrected, counts = apply_protocol(
            obs, x, settings.protocol, settings.references
        )
    else:
        filtered, corrected, counts = obs, x, {}
    if corrected.shape != (len(filtered), x.shape[1]):
        raise ValueError("Protocol returned inconsistent prediction shape")
    coverage = {f"count_{k}": int(v) for k, v in counts.items()}
    coverage["reports_available"] = len(obs)
    coverage["reports_retained"] = len(filtered)
    records = list(_statistics(filtered, corrected, regions, settings.by))
    records.append(coverage)
    return pd.DataFrame(records).assign(init=init, lead_time=lead)


def publish_item(settings, root, time, rank, comm, device, pending, executor=None):
    """Keep collectives on the rollout thread and hand CPU samples to the writer."""
    cycles = defaultdict(list)
    with comm.checked("sample observations"):
        for future in pending:
            valid, obs, local = future.result()
            cycles[valid].append((obs, local))
        pending.clear()
    if not comm.all_agree(len(cycles), device):
        raise ValueError("Inconsistent observation lead counts")
    samples = []
    versions = set()
    for valid in sorted(cycles):
        with comm.checked("pack observations"):
            frames, arrays = zip(*cycles.pop(valid))
            versions.update(str(frame.attrs["qc_version"]) for frame in frames)
            obs = pd.concat(frames, ignore_index=True)
            local = torch.as_tensor(np.concatenate(arrays), device=device)
        if not comm.all_agree(len(obs), device):
            raise ValueError(f"Different report counts at {valid}")
        buffers, _ = comm.all_gather(local)
        with comm.checked("collect observations"):
            if comm.is_root:
                samples.append((valid, obs, torch.cat(buffers, dim=1).cpu().numpy()))
    with comm.checked("publish observations"):
        if comm.is_root:
            if len(versions) != 1:
                raise ValueError(f"Expected one observation QC version, got {versions}")
            args = (
                settings,
                root,
                pd.Timestamp(time),
                rank,
                comm.group.ensemble_size,
                samples,
                versions.pop(),
            )
            if executor is not None:
                return executor.submit(_publish, *args)
            _publish(*args)
    return None


def _publish(settings, root, init, rank, size, samples, version):
    name = f"{init:%Y%m%dT%H%M}_r{rank:04d}.parquet"
    regions = standard_regions()
    results = []
    pair_path = root / "pairs" / name
    temp = pair_path.with_suffix(".parquet.tmp")
    writer = None

    def write_pairs(raw):
        import pyarrow as pa
        import pyarrow.parquet as pq

        nonlocal writer
        table = pa.Table.from_pandas(raw, preserve_index=False)
        if writer is None:
            temp.parent.mkdir(parents=True, exist_ok=True)
            writer = stack.enter_context(
                pq.ParquetWriter(temp, table.schema, compression="zstd")
            )
        elif table.column_names != writer.schema.names:
            if set(table.column_names) != set(writer.schema.names):
                raise ValueError("Observation pair columns changed between leads")
            table = table.select(writer.schema.names)
        writer.write_table(table)

    with ExitStack() as stack:
        for valid, obs, x in samples:
            results.append(_score(settings, init, valid, obs, x, regions, write_pairs))
    part = pd.concat(results, ignore_index=True)
    if writer is not None:
        temp.replace(pair_path)
    part.attrs.update(qc_version=version, **_metadata(settings, size))
    _write(part, root / "parts" / name)


def _metadata(settings, size):
    return dict(
        archive=settings.archive,
        protocol=settings.protocol,
        references=settings.references,
        ensemble_size=size,
    )


def finalize(settings: ObservationSettings, root: Path, size: int) -> None:
    """Rebuild both stores from completed per-initialization statistics."""
    parts = [pd.read_parquet(p) for p in sorted((root / "parts").glob("*.parquet"))]
    if not parts:
        return
    attrs = parts[0].attrs
    if any(p.attrs != attrs for p in parts) or any(
        attrs.get(k) != v for k, v in _metadata(settings, size).items()
    ):
        raise ValueError("Incompatible observation parts; rerun with overwrite")
    table = pd.concat(parts, ignore_index=True)
    leading = ["init", "lead_time"]
    mask = table.reports_available.notna()
    counts = [c for c in table if c.startswith(("count_", "reports_"))]
    coverage = table.loc[mask, leading + counts].set_index(leading).to_xarray()
    coverage = coverage.assign_coords(valid_time=coverage.init + coverage.lead_time)
    stats = xr.Dataset()
    scores = xr.Dataset()
    if (~mask).any():
        index = [*leading, "region", *settings.by]
        frame = table.loc[~mask].drop(columns=counts).set_index(index)
        if size > 1:
            for key in ("sse_member", "sae_member"):
                members = pd.DataFrame(np.stack(frame.pop(key)), index=frame.index)
                stats[key] = (
                    members.to_xarray()
                    .to_array("ensemble")
                    .transpose(*index, "ensemble")
                )
        stats.update(frame.to_xarray())
        scores = xr.Dataset(_finalize_metrics(stats.data_vars, size))
        scores["count"] = stats.w_sum
    for ds, name in ((stats, "stats"), (scores, "scores")):
        ds = xr.merge([ds, coverage], join="outer")
        ds = ds.rename(init="time").transpose(
            "time", "region", "ensemble", "lead_time", ..., missing_dims="ignore"
        )
        ds.attrs.update(attrs)
        ds.to_zarr(root / f"{name}.zarr", mode="w", consolidated=True)
