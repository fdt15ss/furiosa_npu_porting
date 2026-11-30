"""LLM construction shared by the NPU scripts.

NPU_DEVICES picks the cards: "npu:4" (one card) or "npu:4,npu:5" (both cards). By default the first card
furiosa-smi lists. Without `devices` furiosa-llm uses every visible card.
With two cards furiosa-llm infers the layout from the FXB: a 1-card FXB (tp 8) runs as 2 data-parallel replicas,
the DUAL FXB (tp 16) runs as one tensor-parallel model over both cards.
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
    print("devices", devices, "fxb", fxb, flush=True)
    devices = devices.split(",") if "," in devices else devices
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
