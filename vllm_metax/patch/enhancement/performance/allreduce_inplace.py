# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Experimental TP2 all-reduce that reuses the input allocation."""

from __future__ import annotations

from functools import wraps

import torch

from vllm.distributed.parallel_state import GroupCoordinator

from vllm_metax.patch.utils import patch


_original_all_reduce = GroupCoordinator.all_reduce


@patch("vllm.distributed.parallel_state", "GroupCoordinator.all_reduce")
@wraps(_original_all_reduce)
def _all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
    if self.world_size == 1:
        return input_

    communicator = self.device_communicator
    pynccl_comm = (
        None if communicator is None else getattr(communicator, "pynccl_comm", None)
    )
    is_tp_group = self.unique_name.split(":", 1)[0] == "tp"
    if (
        not is_tp_group
        or self.world_size != 2
        or pynccl_comm is None
        or pynccl_comm.disabled
        or not input_.is_cuda
        or not input_.is_contiguous()
        or input_.dtype not in (torch.bfloat16, torch.float16)
    ):
        return _original_all_reduce(self, input_)

    from vllm.v1.worker.ubatching import (
        dbo_switch_to_comm_sync,
        dbo_yield_and_switch_from_comm_to_compute,
    )

    dbo_switch_to_comm_sync("all-reduce-inplace")
    try:
        output = pynccl_comm.all_reduce(input_, out_tensor=input_)
    finally:
        dbo_yield_and_switch_from_comm_to_compute("all-reduce-inplace")

    if output is None:
        return _original_all_reduce(self, input_)
    return output
