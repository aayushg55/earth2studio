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

"""Online scoring against observations.

With a conventional ``archive``, ``healda_obs`` supplies reports and the
protocol. Group roots publish optional raw pairs and sufficient statistics
under ``store_dir``; finalization writes ``stats.zarr`` and ``scores.zarr``.
``time`` is the initialization and ``valid_time`` is ``time + lead_time``.
``count_*`` holds protocol counts by initialization and lead::

    scoring:
      online:
        observations:
          archive: /path/to/reports
          protocol: wmo
          references: [era5, ifs_hres]
          pairs: true  # obs_scores/pairs/<init>_r<rank>.parquet

For legacy cache and PrepBUFR runs the forecast is scored against the
observations valid at ``IC + lead``, without writing the forecast.  The
observation methodology (reading, quality control, the time window, the
interpolation to observation points and the per-region scores) is the
``obs_scoring`` package beside this module, whose ``score.cycle_observations``
and ``score.score_cycle`` this module calls on the in-memory forecast.  They
run in spawned worker processes, so their CPU work overlaps the next model
step.

Per IC and rank, the scores (the scorer's per-cycle table plus ``init``,
``lead_time`` and, for ensembles, ``member``) and optionally the matched
pairs (the scorer's pairs columns plus ``lead`` in hours and ``init``) are
written under ``output.path/<store_dir>``.  :func:`finalize_observation_scores`
gathers the score tables into ``<store_dir>/<system>/scores_<label>.zarr``,
the scorer's store layout with leading ``(init, lead_time[, member])``
dimensions in place of ``time`` and the valid time as a ``time``
coordinate.

Legacy settings (absent or null ``observations`` disables both paths)::

    scoring:
      online:
        observations:
          obs: conventional                     # or vad / aircraft
          cache: /path/to/nnja-ai-mirror        # obs=conventional
          archive: null                         # PrepBUFR archive, obs=vad/aircraft
          stations: all                         # all | withheld | kept
          by_dataset: false
          dedupe_surface: false
          elevation_correct: false              # tas / sp to the station elevation
          orography: null                       # ERA5 z invariant .nc, elevation_correct
          vertical: pressure                    # pressure | height
          pairs: false
          system: null                          # null -> run_id
          store_dir: obs_scores
          workers: 2
          stage_async: false                 # overlap one CUDA transfer with grid scoring
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as tmp
import xarray as xr
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from earth2studio.run.work import WorkItem
from earth2studio.utils.coords import CoordSystem


def _online_marker_name(time: np.datetime64) -> str:
    stamp = str(time.astype("datetime64[s]")).replace("-", "").replace(":", "")
    return f"{stamp}.done"


# earth2studio surface names -> observation-scorer channel names.  Pressure-level
# variables map by rule: z500 -> Z500 (geopotential), t/u/v/q likewise.
SURFACE_NAMES = {
    "t2m": "tas",
    "u10m": "uas",
    "v10m": "vas",
    "d2m": "d2m",
    "sp": "sp",
    "msl": "pres_msl",
}
_LEVEL_RE = re.compile(r"^([zqtuv])(\d+)$")


def scorer_name(variable: str) -> str | None:
    """Observation-scorer channel name of an earth2studio variable, or None."""
    if variable in SURFACE_NAMES:
        return SURFACE_NAMES[variable]
    match = _LEVEL_RE.match(variable)
    if match is None:
        return None
    return f"{match.group(1).upper()}{match.group(2)}"


@dataclass(frozen=True)
class ObservationSettings:
    """Parsed ``scoring.online.observations`` block (see the module docstring)."""

    obs: str = "conventional"
    cache: str | None = None
    archive: str | None = None
    protocol: str = "wmo"
    references: list[str] = field(default_factory=lambda: ["era5", "ifs_hres"])
    stations: str = "all"
    by_dataset: bool = False
    dedupe_surface: bool = False
    elevation_correct: bool = False
    orography: str | None = None
    vertical: str = "pressure"
    pairs: bool = False
    system: str = "forecast"
    store_dir: str = "obs_scores"
    workers: int = 2
    stage_async: bool = False

    @property
    def use_archive(self) -> bool:
        return self.archive is not None and self.obs == "conventional"

    @property
    def label(self) -> str:
        return f"{self.stations}_by_dataset" if self.by_dataset else self.stations

    @property
    def by(self) -> tuple[str, ...]:
        return ("dataset", "field") if self.by_dataset else ("field",)

    @property
    def source(self) -> tuple[str, Path | str]:
        location = self.cache if self.obs == "conventional" else self.archive
        if location is None:
            key = "cache" if self.obs == "conventional" else "archive"
            raise ValueError(
                f"scoring.online.observations.{key} is required for obs={self.obs}."
            )
        return self.obs, Path(location) if self.obs == "conventional" else location


def parse_observation_settings(cfg: DictConfig) -> ObservationSettings | None:
    """The ``scoring.online.observations`` block, or None when it is absent."""
    block = cfg.get("scoring", {}).get("online", {}) or {}
    obs_cfg = block.get("observations", None)
    if obs_cfg is None:
        return None
    opts = OmegaConf.to_container(obs_cfg, resolve=True)
    known = set(ObservationSettings.__dataclass_fields__)
    unknown = set(opts) - known
    if unknown:
        raise ValueError(
            f"Unknown scoring.online.observations option(s) {sorted(unknown)}."
        )
    if opts.get("system") is None:
        opts["system"] = str(cfg.get("run_id", "forecast"))
    settings = ObservationSettings(**opts)
    if settings.use_archive:
        if not settings.archive or not isinstance(settings.references, list):
            raise ValueError("Expected a nonempty archive and a list of references.")
        return settings
    settings.source  # noqa: B018  (validates cache / archive up front)
    if settings.elevation_correct and not (
        settings.orography and Path(settings.orography).is_file()
    ):
        raise ValueError(
            "scoring.online.observations.elevation_correct needs orography: the path of "
            "the ERA5 invariant surface geopotential file "
            "(e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc); "
            f"got {settings.orography!r}."
        )
    return settings


STANDARD_REGIONS = Path(__file__).parents[1] / "scorecard/cfg/regions/standard.yaml"


def standard_regions() -> dict:
    """The scorecard's standard regions plus ``global``."""
    import yaml

    from .regions import parse_regions

    return parse_regions(
        {"global": None, **yaml.safe_load(STANDARD_REGIONS.read_text())}
    )


def store_root(cfg: DictConfig, settings: ObservationSettings) -> Path:
    return Path(cfg.output.path) / settings.store_dir


def _done_dir(root: Path, settings: ObservationSettings) -> Path:
    if settings.use_archive:
        return root / "done"
    return root / "done" / settings.system


def _ic_outputs(root: Path, settings: ObservationSettings, time) -> list[Path]:
    """Every part, pairs file and done marker of one IC, from any rank."""
    stamp = f"{pd.Timestamp(time):%Y%m%dT%H%M}_r*.parquet"
    dirs = [
        root / "parts" / settings.system,
        root / "pairs" / settings.stations / settings.system,
    ]
    if settings.use_archive:
        dirs = [root / "parts", root / "pairs"]
    files = [f for d in dirs for f in d.glob(stamp)]
    marker = _done_dir(root, settings) / _online_marker_name(np.datetime64(time))
    return files + ([marker] if marker.exists() else [])


def filter_observation_completed(
    times: list[np.datetime64], cfg: DictConfig
) -> list[np.datetime64]:
    """IC times without an observation-score done marker; none when scoring is off."""
    settings = parse_observation_settings(cfg)
    if settings is None:
        return []
    done = _done_dir(store_root(cfg, settings), settings)
    have = {f.name for f in done.glob("*.done")} if done.exists() else set()
    if settings.use_archive:
        parts = {
            path.name.split("_r")[0]
            for path in (done.parent / "parts").glob("*_r*.parquet")
        }
        return [
            t
            for t in times
            if _online_marker_name(t) not in have
            or f"{pd.Timestamp(t):%Y%m%dT%H%M}" not in parts
        ]
    return [t for t in times if _online_marker_name(t) not in have]


def clear_observation_scores(cfg: DictConfig) -> None:
    """Remove every part, pairs file and done marker, for an overwrite run."""
    import shutil

    settings = parse_observation_settings(cfg)
    if settings is None:
        return
    root = store_root(cfg, settings)
    if settings.use_archive:
        for name in ("parts", "pairs", "done", "stats.zarr", "scores.zarr"):
            path = root / name
            if path.exists():
                shutil.rmtree(path)
        return
    for d in (
        root / "parts" / settings.system,
        root / "pairs" / settings.stations / settings.system,
        _done_dir(root, settings),
    ):
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Worker side: runs in spawned processes importing the scorer package.
# ---------------------------------------------------------------------------

_worker: dict[str, Any] = {}


def _init_worker(settings: ObservationSettings) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from .obs_scoring import fields, score

    _worker.update(
        settings=settings,
        score=score,
        fields=fields,
        regions=standard_regions(),
        obs={},
        orography={},
    )


def _orography(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """ERA5 terrain on the forecast grid, kept per grid."""
    key = (lat.size, float(lat[0]), lon.size, float(lon[0]))
    cache = _worker["orography"]
    if key not in cache:
        cache[key] = _worker["fields"].era5_orography_on(
            lat, lon, _worker["settings"].orography
        )
    return cache[key]


def _cycle_obs(valid: pd.Timestamp) -> pd.DataFrame | None:
    """Observations of one valid time, kept for the next few ICs that share it."""
    cache = _worker["obs"]
    if valid not in cache:
        s = _worker["settings"]
        cache[valid] = _worker["score"].cycle_observations(
            s.source, valid, s.stations, s.dedupe_surface
        )
        while len(cache) > 64:
            cache.pop(next(iter(cache)))
    return cache[valid]


def _score_step(
    init: np.datetime64,
    lead: np.timedelta64,
    member: int | None,
    names: Sequence[str],
    values: torch.Tensor,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame | None] | None:
    """Scores (and pairs) of one (IC, lead, member) field set; None without observations."""
    import xarray as xr

    s = _worker["settings"]
    valid = pd.Timestamp(init + lead)
    obs = _cycle_obs(valid)
    if obs is None or obs.empty:
        return None
    index = {n: i for i, n in enumerate(names)}
    array = values.numpy()

    def fields_at(wanted: list[str]) -> xr.Dataset:
        data = {n: (("lat", "lon"), array[index[n]]) for n in wanted if n in index}
        if "orography" in wanted:
            data["orography"] = (("lat", "lon"), _orography(lat, lon))
        return xr.Dataset(data, coords={"lat": lat, "lon": lon})

    table, paired = _worker["score"].score_cycle(
        fields_at,
        obs,
        valid,
        _worker["regions"],
        s.by,
        s.vertical,
        s.elevation_correct,
        s.pairs,
    )
    extra = {"init": pd.Timestamp(init), "lead_time": pd.Timedelta(lead)}
    if member is not None:
        extra["member"] = member
    table = table.assign(**extra)
    if paired is not None:
        paired = paired.assign(
            lead=np.int16(pd.Timedelta(lead) // pd.Timedelta(hours=1)),
            init=pd.Timestamp(init),
            **({"member": member} if member is not None else {}),
        )
    return table, paired


def _gather_store(settings: ObservationSettings, root: str) -> str:
    """Gather per-rank score tables into the scorer's Zarr layout."""
    from .obs_scoring import report

    parts = sorted((Path(root) / "parts" / settings.system).glob("*.parquet"))
    if not parts:
        return "no observation score parts"
    table = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    leading = ["init", "lead_time", *(["member"] if "member" in table else [])]
    valid = table.drop_duplicates(["init", "lead_time"]).set_index(
        ["init", "lead_time"]
    )["time"]
    table = table.drop(columns="time").assign(
        system=settings.system, stations=settings.stations
    )
    ds = report.to_dataset(table, leading=tuple(leading))
    ds = ds.assign_coords(
        time=valid.to_xarray().reindex(init=ds.init, lead_time=ds.lead_time)
    )
    path = report.score_store(Path(root), settings.system, settings.label)
    ds.to_zarr(path, mode="w")
    return f"{len(parts)} IC parts -> {path}"


# ---------------------------------------------------------------------------
# Forecast side
# ---------------------------------------------------------------------------


def _spawn_pool(settings: ObservationSettings, workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=tmp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(settings,),
    )


class ObservationScorer:
    """Scores each yielded forecast chunk against observations (see module docstring).

    Driven like :class:`src.online.OnlineScorer`: :meth:`begin_item`,
    :meth:`update` per yielded chunk, :meth:`finish_item`.

    Parameters
    ----------
    cfg : DictConfig
        Full Hydra config.
    settings : ObservationSettings
        Parsed ``scoring.online.observations`` block.
    ensemble_size : int
        Ensemble size; above 1 the outputs carry a ``member`` column.
    rank : int
        Global rank, for per-rank output file names.
    comm : GroupComm
        The ensemble group: its root clears an IC's earlier outputs and writes
        the IC's done marker once every rank of the group has written.
    device : torch.device
        Device that produces forecast tensors.
    """

    def __init__(
        self,
        cfg: DictConfig,
        settings: ObservationSettings,
        ensemble_size: int,
        rank: int,
        comm: Any,
        device: torch.device,
    ) -> None:
        self._settings = settings
        self._root = store_root(cfg, settings)
        self._members = ensemble_size > 1
        self._rank = rank
        self._comm = comm
        self._staging = None
        self._staged: Future | None = None
        if settings.stage_async and device.type == "cuda":
            self._stream = torch.cuda.Stream(device=device)
            self._staging = ThreadPoolExecutor(max_workers=1)
        self._device = device
        self._pool = (
            ThreadPoolExecutor(max_workers=settings.workers)
            if settings.use_archive
            else _spawn_pool(settings, settings.workers)
        )
        self._item: WorkItem | None = None
        self._pending: list[Future] = []
        self._publication: tuple[WorkItem, Future | None] | None = None
        self._defer = False

    def wrap_sync(self, sync):
        """Join observation writes at the same progress boundary as grid writes."""
        from earth2studio.run.pipeline import DeferredSync

        if not self._settings.use_archive or not isinstance(sync, DeferredSync):
            return sync
        self._defer = True

        def flush() -> None:
            self._finish_publication()
            sync.flush()

        return DeferredSync(flush)

    def begin_item(self, item: WorkItem) -> None:
        # Outputs of an earlier, unfinished attempt at this IC, possibly from
        # other ranks. The group runs an IC in lockstep, so no peer has written
        # this IC's outputs before the root clears them here.
        if self._comm.is_root:
            for path in _ic_outputs(self._root, self._settings, item.time):
                path.unlink(missing_ok=True)
        self._item = item
        self._pending = []

    def update(self, x: torch.Tensor, coords: CoordSystem) -> None:
        if self._staging is None:
            self._submit(x, coords)
            return
        # Surface transfer failures on all ranks at finish_item.
        if self._staged is not None and self._staged.exception() is not None:
            return
        ready = torch.cuda.current_stream(x.device).record_event()

        @torch.no_grad()
        def stage() -> None:
            with torch.cuda.stream(self._stream):
                self._stream.wait_event(ready)
                self._submit(x, coords)

        self._staged = self._staging.submit(stage)

    def _submit(self, x: torch.Tensor, coords: CoordSystem) -> None:
        if self._item is None:
            raise RuntimeError("ObservationScorer.update called before begin_item.")
        dims = list(coords)
        for dim in ("batch", "time"):
            if dim in dims:
                x = x.squeeze(dims.index(dim))
                dims.remove(dim)
        if "ensemble" not in dims:
            x = x.unsqueeze(0)
            dims.insert(0, "ensemble")
            members = self._item.member_ids or (0,)
        else:
            members = [int(m) for m in coords["ensemble"]]
        x = x.permute(
            dims.index("lead_time"),
            dims.index("ensemble"),
            dims.index("variable"),
            dims.index("lat"),
            dims.index("lon"),
        )
        variables = [str(v) for v in coords["variable"]]
        keep = [(i, scorer_name(v)) for i, v in enumerate(variables)]
        keep = [(i, n) for i, n in keep if n is not None]
        if not keep and not self._settings.use_archive:
            return
        index = torch.tensor([i for i, _ in keep], device=x.device, dtype=torch.long)
        names = [n for _, n in keep]
        lat, lon = np.asarray(coords["lat"]), np.asarray(coords["lon"])
        init = np.datetime64(self._item.time, "ns")
        for k, lead in enumerate(np.asarray(coords["lead_time"])):
            if self._settings.use_archive:
                from .obs_scoring.archive import sample_reports

                if tuple(members) != self._comm.group.member_ids:
                    raise ValueError("Unexpected observation ensemble member order")
                if len(self._pending) >= self._settings.workers:
                    self._pending[-self._settings.workers].exception()
                values = x[k].index_select(1, index).float()
                if values.is_cuda:
                    # Each sampler owns its pinned storage until it releases the array.
                    host = torch.empty_like(values, device="cpu", pin_memory=True)
                    host.copy_(values, non_blocking=True)
                    torch.cuda.current_stream(values.device).synchronize()
                    values = host
                self._pending.append(
                    self._pool.submit(
                        sample_reports,
                        self._settings,
                        pd.Timestamp(init + lead),
                        names,
                        values.cpu().numpy(),
                        lat,
                        lon,
                    )
                )
                continue
            for m, member in enumerate(members):
                values = x[k, m].index_select(0, index).float().cpu().share_memory_()
                self._pending.append(
                    self._pool.submit(
                        _score_step,
                        init,
                        np.timedelta64(lead, "ns"),
                        member if self._members else None,
                        names,
                        values,
                        lat,
                        lon,
                    )
                )

    def finish_item(self, item: WorkItem) -> None:
        future = None
        with self._comm.checked("observation writes"):
            if self._staged is not None:
                self._staged.result()
                self._staged = None
            if not self._settings.use_archive:
                self._write_item(item)
        if self._settings.use_archive:
            from .obs_scoring.archive import publish_item

            future = publish_item(
                self._settings,
                self._root,
                item.time,
                self._rank,
                self._comm,
                self._device,
                self._pending,
                executor=self._pool if self._defer else None,
            )
        self._publication = item, future
        self._item = None
        if not self._defer:
            self._finish_publication()

    def _finish_publication(self) -> None:
        if self._publication is None:
            return
        item, future = self._publication
        self._publication = None
        with self._comm.checked("observation marker"):
            if future is not None:
                future.result()
            if self._comm.is_root:
                marker = _done_dir(self._root, self._settings) / _online_marker_name(
                    np.datetime64(item.time)
                )
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()

    def _write_item(self, item: WorkItem) -> None:
        steps = len(self._pending)
        results = [f.result() for f in self._pending]
        self._pending = []
        results = [r for r in results if r is not None]
        if len(results) < steps:
            logger.warning(
                f"IC {item.time}: {steps - len(results)} of {steps} lead steps "
                "had no observations"
            )
        if not results:
            return
        name = f"{pd.Timestamp(item.time):%Y%m%dT%H%M}_r{self._rank:04d}.parquet"
        _write(
            pd.concat([t for t, _ in results], ignore_index=True),
            self._root / "parts" / self._settings.system / name,
        )
        if self._settings.pairs:
            pairs = [p for _, p in results if p is not None and len(p)]
            if pairs:
                _write(
                    pd.concat(pairs, ignore_index=True),
                    self._root
                    / "pairs"
                    / self._settings.stations
                    / self._settings.system
                    / name,
                )

    def close(self) -> None:
        if self._staging is not None:
            self._staging.shutdown()
        self._pool.shutdown()


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp_path, index=False, compression="zstd")
    tmp_path.rename(path)


class WithObservations:
    """An online scorer followed by an :class:`ObservationScorer` on the same chunks.

    The observation outputs of an IC are written before the inner scorer
    marks the IC done, so a resumed run never skips an IC whose observation
    scores are missing.
    """

    def __init__(self, inner: Any, observations: ObservationScorer) -> None:
        self._inner = inner
        self._observations = observations

    def begin_item(self, item: WorkItem) -> None:
        self._inner.begin_item(item)
        self._observations.begin_item(item)

    def update(self, item: WorkItem, stream: str, x: xr.DataArray) -> None:
        self._observations.update(*x.e2s.to_torch())
        self._inner.update(item, stream, x)

    def finish_item(self, item: WorkItem) -> None:
        self._observations.finish_item(item)
        self._inner.finish_item(item)

    def close(self) -> None:
        self._observations.close()


def finalize_observation_scores(cfg: DictConfig) -> None:
    """Gather the per-IC observation score tables into the scorer's zarr layout."""
    settings = parse_observation_settings(cfg)
    if settings is None:
        return
    if settings.use_archive:
        from .obs_scoring.archive import finalize

        finalize(
            settings, store_root(cfg, settings), int(cfg.get("ensemble_size") or 1)
        )
        return
    message = _gather_store(settings, str(store_root(cfg, settings)))
    logger.info(f"Observation scores: {message}")
