"""LLM construction shared by the NPU scripts.

Runs on ONE RNGD card: NPU_DEVICES (e.g. "npu:4") or, by default, the first card furiosa-smi lists.
Without `devices` furiosa-llm uses every visible card (one replica each), which is not a 1-card measurement.
"""
import os

from furiosa_llm import LLM
from furiosa_llm.metadata.config_types import SchedulerConfig


def first_card() -> str:
    from furiosa_llm.utils import get_available_devices

    devs = get_available_devices()
    if not devs:
        raise SystemExit("no available NPU")
    return ":".join(devs[0].split(":")[:2])  # npu:4:0 -> npu:4


def make_llm(model_dir: str, fxb: str) -> LLM:
    devices = os.environ.get("NPU_DEVICES") or first_card()
    print("devices", devices, flush=True)
    # Without max_io_memory_mb the engine estimates I/O memory with no linear buckets and panics
    # on this hybrid model. Decode-batching profiling and NPU sampling are off for the same reason as qwen36_fp8.
    return LLM(
        model_dir,
        fxb=fxb,
        devices=devices,
        max_model_len=2048,
        max_io_memory_mb=int(os.environ.get("IO_MB", "4096")),
        scheduler_config=SchedulerConfig(profile_guided_decode_batching=False, enable_npu_sampling=False),
    )
