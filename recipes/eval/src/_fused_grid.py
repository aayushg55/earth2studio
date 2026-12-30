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

"""Single-pass statistics for a local latitude-longitude ensemble."""

import torch
import triton
import triton.language as tl

_SCALARS = (
    "w_sum",
    "sse_ensmean",
    "var_ens",
    "sum_wf",
    "sum_wy",
    "sum_wf2",
    "sum_wy2",
    "sum_wfy",
    "crps_t1",
    "crps_t2",
)


@triton.jit
def _partial(
    forecast,
    truth,
    weights,
    out,
    height: tl.constexpr,
    width: tl.constexpr,
    variables: tl.constexpr,
    members: tl.constexpr,
    block: tl.constexpr,
    tiles: tl.constexpr,
):
    v = tl.program_id(1)
    tile = tl.program_id(0)
    row = tile // tiles
    col = tile % tiles * block + tl.arange(0, block)
    p = (v * height + row) * width + col
    m = tl.arange(0, members)
    f = tl.load(
        forecast + p[:, None] + m[None, :] * (variables * height * width),
        col[:, None] < width,
        0.0,
    )
    y = tl.load(truth + p, col < width, 0.0)
    weight = tl.load(weights + row)
    valid = (
        (col < width)
        & (tl.abs(y) < float("inf"))
        & (tl.sum((tl.abs(f) < float("inf")).to(tl.int32), 1) == members)
    )
    dy = tl.where(valid, y, 0.0).to(tl.float64)
    d = tl.where(valid[:, None], f - y[:, None], 0.0)
    dd = d.to(tl.float64)
    s1 = tl.sum(dd, 1)
    s2 = tl.sum(dd * dd, 1)
    mean_error = s1 / members
    mu = dy + mean_error
    # Only the sorted CRPS pair term uses wire precision.
    sd = tl.sort(d.to(tl.bfloat16).to(tl.float32), dim=1)
    shifted = sd - tl.min(sd, 1)[:, None]
    coef = (2 * m + 1 - members).to(tl.float32)
    pair = tl.sum((shifted * coef[None, :]).to(tl.float64), 1)
    below = tl.sum((f < y[:, None]).to(tl.int32), 1)
    hist = tl.histogram(tl.where(valid, below, members + 1), 2 * members)
    stride = height * tiles
    base = out + v * (12 + 2 * members) * stride + tile
    count = tl.sum(valid.to(tl.int32), 0)
    tl.store(base, count * weight)
    tl.store(base + stride, tl.sum(mean_error * mean_error, 0) * weight)
    tl.store(
        base + 2 * stride, tl.sum(s2 - s1 * mean_error, 0) * (weight / (members - 1))
    )
    tl.store(base + 3 * stride, tl.sum(mu, 0) * weight)
    tl.store(base + 4 * stride, tl.sum(dy, 0) * weight)
    tl.store(base + 5 * stride, tl.sum(mu * mu, 0) * weight)
    tl.store(base + 6 * stride, tl.sum(dy * dy, 0) * weight)
    tl.store(base + 7 * stride, tl.sum(mu * dy, 0) * weight)
    tl.store(base + 8 * stride, tl.sum(tl.sum(tl.abs(dd), 1), 0) * weight)
    tl.store(base + 9 * stride, tl.sum(pair, 0) * weight)
    tl.store(base + (10 + m) * stride, tl.sum((d * d).to(tl.float64), 0) * weight)
    bins = tl.arange(0, 2 * members)
    tl.store(base + (10 + members + bins) * stride, hist * weight, bins <= members)
    tl.store(base + (11 + 2 * members) * stride, count)


def score_grid(
    f: torch.Tensor, y: torch.Tensor, weights: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Reduce tiles and drop whole variables containing any nonfinite point."""
    members, variables, height, width = f.shape
    block = 128
    tiles = triton.cdiv(width, block)
    sizes = (len(_SCALARS), members, members + 1, 1)
    out = torch.empty(
        (variables, sum(sizes), height * tiles), device=f.device, dtype=torch.float64
    )
    with torch.cuda.device(f.device):
        _partial[(height * tiles, variables)](
            f, y, weights, out, height, width, variables, members, block, tiles
        )
    data = out.sum(-1)
    data = torch.where(data[:, -1:] == height * width, data, 0.0)
    scalars, errors, ranks, _ = data.T.split(sizes)
    values = dict(zip(_SCALARS, scalars, strict=True))
    values.update(sse_member=errors, rank_counts=ranks)
    return values
