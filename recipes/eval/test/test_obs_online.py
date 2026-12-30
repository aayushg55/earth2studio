# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for online observation scoring (src/obs_online.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from src import obs_online
from src.obs_online import (
    ObservationSettings,
    parse_observation_settings,
    scorer_name,
)

GRAVITY = 9.80665


def test_scorer_names():
    assert scorer_name("t2m") == "tas"
    assert scorer_name("z500") == "Z500"
    assert scorer_name("q850") == "Q850"
    assert scorer_name("tcwv") is None


def test_settings_default_off_and_validated():
    assert parse_observation_settings(OmegaConf.create({"scoring": {}})) is None
    cfg = OmegaConf.create(
        {
            "run_id": "arm",
            "scoring": {"online": {"observations": {"cache": "/m"}}},
        }
    )
    assert parse_observation_settings(cfg).system == "arm"
    cfg.scoring.online.observations.elevation_correct = True
    with pytest.raises(ValueError, match="needs orography"):
        parse_observation_settings(cfg)
    del cfg.scoring.online.observations.elevation_correct
    cfg.scoring.online.observations.typo = 1
    with pytest.raises(ValueError, match="typo"):
        parse_observation_settings(cfg)


def synthetic_step(tmp_path):
    lat = np.linspace(90, -89.75, 720)
    lon = np.arange(1440) * 0.25
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    fields = {
        "tas": 280 + 0.1 * la + 0.01 * lo,
        "uas": np.full_like(la, 3.0),
        "vas": np.full_like(la, 4.0),
        "Z500": GRAVITY * (5500 + la),
    }
    names = list(fields)
    values = torch.tensor(np.stack([fields[n] for n in names]), dtype=torch.float32)
    rng = np.random.default_rng(0)
    n = 40
    obs_lat = rng.uniform(30, 60, n)
    obs_lon = rng.uniform(10, 50, n)
    valid = pd.Timestamp("2026-07-15T12")
    obs = pd.DataFrame(
        {
            "time": valid,
            "lat": np.tile(obs_lat, 3),
            "lon": np.tile(obs_lon, 3),
            "station": np.tile([f"s{i}" for i in range(n)], 3),
            "elevation": 0.0,
            "dataset": "synthetic",
            "field": np.repeat(["tas", "sfcwind", "Z500"], n),
            "obs": np.concatenate(
                [
                    280 + 0.1 * obs_lat + 0.01 * obs_lon + 1.0,
                    np.full(n, 5.0),
                    5500 + obs_lat,
                ]
            ),
        }
    )
    settings = ObservationSettings(cache=str(tmp_path), pairs=True, system="arm")
    return settings, names, values, lat, lon, valid, obs


def test_sampling_and_scores_on_a_synthetic_field(tmp_path):
    settings, names, values, lat, lon, valid, obs = synthetic_step(tmp_path)
    obs_online._init_worker(settings)
    obs_online._worker["obs"][valid] = obs
    init = np.datetime64("2026-07-15T06", "ns")
    lead = np.timedelta64(6, "h").astype("timedelta64[ns]")
    table, pairs = obs_online._score_step(init, lead, None, names, values, lat, lon)

    error = (pairs.model - pairs.obs).groupby(pairs.field)
    np.testing.assert_allclose(error.mean()["tas"], -1.0, atol=2e-4)
    np.testing.assert_allclose(
        error.apply(lambda e: e.abs().max())["sfcwind"], 0, atol=1e-5
    )
    np.testing.assert_allclose(
        error.apply(lambda e: e.abs().max())["Z500"], 0, atol=1e-2
    )
    assert set(pairs.lead) == {6} and set(pairs.init) == {pd.Timestamp(init)}

    glob = table[(table.region == "global") & (table.match == "strict")].set_index(
        "field"
    )
    assert glob.loc["tas", "count"] == 40
    np.testing.assert_allclose(glob.loc["tas", "rmse"], 1.0, atol=2e-4)
    assert (table.time == valid).all() and (table.lead_time == pd.Timedelta(lead)).all()

    root = tmp_path / "store"
    (root / "parts" / "arm").mkdir(parents=True)
    table.to_parquet(root / "parts" / "arm" / "a.parquet")
    obs_online._gather_store(settings, str(root))
    import xarray as xr

    ds = xr.open_zarr(root / "arm" / "scores_all.zarr")
    assert ds.rmse.dims == ("init", "lead_time", "match", "region", "field")
    assert ds.time.values[0, 0] == np.datetime64(valid)


def test_elevation_correction_moves_tas_to_the_station(tmp_path):
    import dataclasses

    import xarray as xr

    settings, names, values, lat, lon, valid, obs = synthetic_step(tmp_path)
    grid_lat, grid_lon = np.linspace(90, -90, 721), np.arange(1440) * 0.25
    height = 1000 * np.cos(np.deg2rad(grid_lat))[:, None] + 0 * grid_lon
    orography = tmp_path / "orography.nc"
    xr.Dataset(
        {"Z": (("time", "latitude", "longitude"), GRAVITY * height[None])},
        coords={"latitude": grid_lat, "longitude": grid_lon},
    ).to_netcdf(orography)
    settings = dataclasses.replace(settings, orography=str(orography))
    init = np.datetime64("2026-07-15T06", "ns")
    lead = np.timedelta64(6, "h").astype("timedelta64[ns]")
    model = {}
    for correct in (False, True):
        obs_online._init_worker(
            dataclasses.replace(settings, elevation_correct=correct)
        )
        obs_online._worker["obs"][valid] = obs
        _, pairs = obs_online._score_step(init, lead, None, names, values, lat, lon)
        model[correct] = pairs[pairs.field == "tas"].model.to_numpy()

    tas = obs[obs.field == "tas"]
    terrain = 1000 * np.cos(np.deg2rad(tas.lat.values))
    # Stations at 0 m: the model's 2 m temperature warms by the lapse rate over its terrain.
    np.testing.assert_allclose(model[True] - model[False], 0.0065 * terrain, atol=0.3)


def test_resume_reruns_ics_without_observation_scores_and_overwrite_clears(tmp_path):
    cfg = OmegaConf.create(
        {
            "run_id": "arm",
            "output": {"path": str(tmp_path)},
            "scoring": {"online": {"observations": {"cache": "/m"}}},
        }
    )
    settings = parse_observation_settings(cfg)
    root = obs_online.store_root(cfg, settings)
    times = [np.datetime64("2026-06-01T06"), np.datetime64("2026-06-01T18")]
    done = obs_online._done_dir(root, settings)
    done.mkdir(parents=True)
    (done / obs_online._online_marker_name(times[0])).touch()
    part = root / "parts" / settings.system / "20260601T0600_r0001.parquet"
    part.parent.mkdir(parents=True)
    part.touch()

    assert obs_online.filter_observation_completed(times, cfg) == times[1:]
    assert part in obs_online._ic_outputs(root, settings, times[0])
    obs_online.clear_observation_scores(cfg)
    assert obs_online.filter_observation_completed(times, cfg) == times
    assert not part.exists()
    off = OmegaConf.create({"scoring": {}})
    assert obs_online.filter_observation_completed(times, off) == []


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_pipeline_replays_only_missing_observation_markers(
    tmp_path, monkeypatch, device
):
    from concurrent.futures import ThreadPoolExecutor

    import main

    from test.test_online import _online_cfg

    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA staging requires a GPU")
    cfg = _online_cfg(tmp_path, 2)
    cfg.model_lookahead = cfg.prefetch_ic = True
    cfg.scoring.online.packed = cfg.scoring.online.defer_stats_writes = True
    cfg.scoring.online.observations = {
        "cache": str(tmp_path),
        "system": "toy",
        "stage_async": device == "cuda:0",
    }
    calls = []

    def record(init, lead, member, names, values, lat, lon):
        assert values.device.type == "cpu" and values.is_shared()
        calls.append((init, lead, member))

    monkeypatch.setattr(obs_online, "_score_step", record)
    monkeypatch.setattr(
        obs_online, "_spawn_pool", lambda settings, n: ThreadPoolExecutor(1)
    )
    main.run(cfg, device)
    assert len(set(calls)) == len(calls) == 12
    assert {member for _, _, member in calls} == {0, 1}
    first = min(init for init, _, _ in calls)
    settings = parse_observation_settings(cfg)
    done = obs_online._done_dir(obs_online.store_root(cfg, settings), settings)
    (done / obs_online._online_marker_name(first)).unlink()
    calls.clear()
    cfg.resume = True
    main.run(cfg, device)
    assert len(calls) == 6
    assert {init for init, _, _ in calls} == {first}


def _load_reports(archive, valid, references):
    assert archive == "/reports" and references == ["era5", "ifs_hres"]
    obs = pd.DataFrame(
        dict(
            report_id=[1, 2, 3],
            field=["tas", "tas", "Q850"],
            time=valid,
            lat=0.0,
            lon=0.0,
            obs=[2.0, 50.0, 0.0],
            era5=1.0,
            ifs_hres=2.0,
        )
    )
    obs.attrs["qc_version"] = "synthetic"
    return obs


def _apply_protocol(obs, predictions, protocol, references):
    assert protocol == "wmo" and references == ["era5", "ifs_hres"]
    assert list(obs.report_id) == [1, 2]
    predictions += 1
    return obs.iloc[:1], predictions[:1], {"rejected": 1}


def _install_protocol(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules,
        "healda_obs",
        SimpleNamespace(load_reports=_load_reports, apply_protocol=_apply_protocol),
    )


@pytest.mark.parametrize("size", [1, 2])
def test_archive_pipeline(tmp_path, monkeypatch, size):
    import main
    import xarray as xr

    from test.test_online import _online_cfg

    _install_protocol(monkeypatch)
    cfg = _online_cfg(tmp_path, size)
    cfg.ensemble_size = size
    cfg.scoring.online.observations = {"archive": "/reports", "pairs": size > 1}
    main.run(cfg, "cpu")
    root = tmp_path / "outputs" / "obs_scores"
    stats = xr.open_zarr(root / "stats.zarr")
    scores = xr.open_zarr(root / "scores.zarr")
    assert scores.attrs["qc_version"] == "synthetic"
    assert scores.attrs["protocol"] == "wmo"
    assert scores.attrs["references"] == ["era5", "ifs_hres"]
    assert scores.count_rejected.shape == (2, 3)
    assert scores.valid_time.dims == ("time", "lead_time")
    np.testing.assert_array_equal(scores.valid_time, scores.time + scores.lead_time)
    np.testing.assert_array_equal(scores.count_rejected, 1)
    assert list(scores.field.values) == ["tas"]
    np.testing.assert_array_equal(stats.w_sum.sel(region="global"), 1)
    if size == 1:
        assert "crps" not in scores and "ensemble" not in scores.dims
        assert not (root / "pairs").exists()
    else:
        assert scores.sizes["ensemble"] == 2
        assert scores.mse.dims == ("time", "region", "ensemble", "lead_time", "field")
        assert len(list(root.glob("pairs/*_r*.parquet"))) == 2
        assert "crps" in scores
    cfg.resume = True
    next(root.glob("parts/*.parquet")).unlink()
    main.run(cfg, "cpu")
    assert len(list(root.glob("parts/*.parquet"))) == 2
    assert xr.open_zarr(root / "scores.zarr").sizes == scores.sizes


def test_deferred_archive_failure_and_resume(tmp_path, monkeypatch):
    from threading import Event

    import main
    from src.obs_scoring import archive

    from test.test_online import T1, _online_cfg

    _install_protocol(monkeypatch)
    cfg = _online_cfg(tmp_path, 2, ["scoring.online.defer_stats_writes=true"])
    cfg.scoring.online.observations = {"archive": "/reports", "pairs": True}
    root = tmp_path / "outputs" / "obs_scores"
    following = Event()
    begin = obs_online.ObservationScorer.begin_item

    def start(scorer, item):
        begin(scorer, item)
        if item.time == T1:
            following.set()

    def fail(*args):
        assert following.wait(10)
        raise OSError("part write failed")

    with monkeypatch.context() as patch:
        patch.setattr(obs_online.ObservationScorer, "begin_item", start)
        patch.setattr(archive, "_write", fail)
        with pytest.raises(OSError, match="part write failed"):
            main.run(cfg, "cpu")
    assert not list(root.glob("done/*"))
    assert len(list(root.glob("pairs/*.parquet"))) == 1
    cfg.resume = True
    main.run(cfg, "cpu")
    for directory in ("done", "parts", "pairs"):
        assert len(list((root / directory).iterdir())) == 2


def test_pair_schema_across_outage(tmp_path, monkeypatch):
    from src.obs_scoring.archive import _publish

    _install_protocol(monkeypatch)
    settings = ObservationSettings(archive="/reports", pairs=True)
    init = pd.Timestamp("2026-05-05")
    samples = []
    for lead in (0, 6):
        valid = init + pd.Timedelta(hours=lead)
        obs = _load_reports(settings.archive, valid, settings.references).iloc[:2]
        if not lead:
            obs = obs[obs.columns[::-1]]
        samples.append((valid, obs, np.array([[3., 5.], [4., 6.]]) + lead))
    _publish(settings, tmp_path, init, 0, 2, samples, "synthetic")
    pairs = pd.read_parquet(next((tmp_path / "pairs").glob("*.parquet")))
    np.testing.assert_array_equal(pairs.report_id, [1, 2, 1, 2])
    np.testing.assert_array_equal(pairs.m00, [3, 4, 9, 10])
    np.testing.assert_array_equal(pairs.m01, [5, 6, 11, 12])
    samples[-1][1]["unexpected"] = 1
    with pytest.raises(ValueError, match="columns changed"):
        _publish(settings, tmp_path, init, 0, 2, samples, "synthetic")


def test_archive_deterministic_pairs_before_filtering(tmp_path, monkeypatch):
    from concurrent.futures import Future

    import xarray as xr
    from src.obs_scoring.archive import finalize, publish_item
    from src.online import GroupComm, group_for_rank

    _install_protocol(monkeypatch)
    comm = GroupComm(group_for_rank(0, 1, 1, 1), device="cpu")
    settings = ObservationSettings(archive="/reports", pairs=True)
    valid = pd.Timestamp("2024-01-01")
    obs = _load_reports(settings.archive, valid, settings.references).iloc[:2]
    future = Future()
    future.set_result((valid, obs, np.array([[3.0], [4.0]])))
    publish_item(settings, tmp_path, valid, 0, comm, torch.device("cpu"), [future])
    pairs = pd.read_parquet(tmp_path / "pairs/20240101T0000_r0000.parquet")
    np.testing.assert_array_equal(pairs.model, [3.0, 4.0])
    finalize(settings, tmp_path, 1)
    scores = xr.open_zarr(tmp_path / "scores.zarr").sel(region="global").squeeze()
    assert scores.mse == 4
    assert scores.reports_retained == 1


def test_archive_unsupported_only(tmp_path, monkeypatch):
    from concurrent.futures import Future

    import xarray as xr
    from src.obs_scoring.archive import finalize, publish_item, sample_reports
    from src.online import GroupComm, group_for_rank

    _install_protocol(monkeypatch)
    comm = GroupComm(group_for_rank(0, 1, 1, 1), device="cpu")
    settings = ObservationSettings(archive="/reports")
    valid = pd.Timestamp("2024-01-01")
    future = Future()
    future.set_result(
        sample_reports(
            settings, valid, ["Z500"], np.zeros((1, 1, 2, 2)), [90, -90], [0, 180]
        )
    )
    publish_item(settings, tmp_path, valid, 0, comm, torch.device("cpu"), [future])
    finalize(settings, tmp_path, 1)
    scores = xr.open_zarr(tmp_path / "scores.zarr")
    assert scores.reports_available.values.item() == 0
    assert "mse" not in scores


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA staging")
def test_archive_staging_owns_host_buffer(tmp_path, monkeypatch):
    from threading import Event

    from src.obs_scoring import archive
    from src.online import GroupComm, group_for_rank

    first, second = Event(), Event()

    def delayed_sample(settings, valid, names, values, lat, lon):
        assert torch.from_numpy(values).is_pinned()
        if valid.hour == 0:
            first.set()
            assert second.wait(20)
        else:
            second.set()
        np.testing.assert_array_equal(values, valid.hour + 1)

    monkeypatch.setattr(archive, "sample_reports", delayed_sample)
    device = torch.device("cuda:0")
    settings = ObservationSettings(archive="/reports", stage_async=True, workers=2)
    comm = GroupComm(group_for_rank(0, 1, 1, 1), None, device)
    cfg = OmegaConf.create({"output": {"path": str(tmp_path)}})
    scorer = obs_online.ObservationScorer(cfg, settings, 1, 0, comm, device)
    item = obs_online.WorkItem(np.datetime64("2026-01-01"), np.timedelta64(6, "h"))
    scorer.begin_item(item)
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            for hour in (0, 6):
                coords = dict(
                    ensemble=np.array([0]),
                    lead_time=np.array([hour], dtype="timedelta64[h]"),
                    variable=np.array(["t2m"]),
                    lat=np.array([90.0, -90.0]),
                    lon=np.array([0.0, 180.0]),
                )
                x = torch.full((1, 1, 1, 2, 2), hour + 1.0, device=device)
                scorer.update(x, coords)
                scorer._staged.result(timeout=20)
                assert first.wait(20)
        for future in scorer._pending:
            future.result(timeout=20)
    finally:
        second.set()
        scorer.close()


def _archive_rank(rank, tmp_path):
    import torch.distributed as dist
    from src.online import GroupComm, group_for_rank

    from earth2studio.run.pipeline import DeferredSync

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/group", rank=rank, world_size=2
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            _install_protocol(patch)
            comm = GroupComm(group_for_rank(rank, 2, 2, 1), dist.group.WORLD, "cpu")
            cfg = OmegaConf.create({"output": {"path": str(tmp_path)}})
            settings = ObservationSettings(archive="/reports", pairs=True)
            scorer = obs_online.ObservationScorer(
                cfg, settings, 2, rank, comm, torch.device("cpu")
            )
            item = obs_online.WorkItem(
                np.datetime64("2026-01-01"), np.timedelta64(6, "h")
            )
            coords = dict(
                ensemble=np.array([rank]),
                lead_time=np.array([6], dtype="timedelta64[h]"),
                variable=np.array(["t2m"]),
                lat=np.array([90.0, -90.0]),
                lon=np.array([0.0, 180.0]),
            )
            sync = scorer.wrap_sync(DeferredSync(lambda: None))
            scorer.begin_item(item)
            scorer.update(torch.full((1, 1, 1, 2, 2), 2.0 + 2 * rank), coords)
            scorer.finish_item(item)
            sync.flush()
            scorer.close()
    finally:
        dist.destroy_process_group()


def test_archive_distributed(tmp_path):
    import xarray as xr
    from src.obs_scoring.archive import finalize

    torch.multiprocessing.spawn(_archive_rank, (tmp_path,), nprocs=2)
    root = tmp_path / "obs_scores"
    finalize(ObservationSettings(archive="/reports", pairs=True), root, 2)
    pairs = pd.read_parquet(root / "pairs/20260101T0000_r0000.parquet")
    np.testing.assert_array_equal(
        pairs[["report_id", "m00", "m01"]], [[1, 2, 4], [2, 2, 4]]
    )
    scores = xr.open_zarr(root / "scores.zarr").sel(region="global").squeeze()
    np.testing.assert_allclose(scores.mse, [1, 9])
    assert scores.ensemble_mean_mse == 4
    assert scores.ensemble_variance == 2
    assert scores.crps == 1
    assert scores.bias == 2
