"""Pinned GS-IR subprocess for the shared training queue."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import subprocess
from threading import Event, Thread
from time import perf_counter

import torch

from tennis_s1.bake import bake_chunk, join_chunks, probe_native_bake
from tennis_s1.fit import fit, model_from_checkpoint, require_completed
from tennis_s1.fixture import fixture_job
from tennis_s1.inputs import digest, read_json
from tennis_s1.relight import relight
from tennis_s1.shadow_probe import probe


LIMIT_MIB = 13 * 1024
LIMIT_RSS_KIB = 8 * 1024**2


def sample_device():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=4,
    ).stdout.strip().splitlines()
    if len(result) != 1:
        raise RuntimeError("The queue runner expects one physical GPU")
    return int(result[0])


class Measurements:
    def __init__(self, output):
        self.output = output.open("x")
        self.peak = 0
        self.done = Event()

    def start(self):
        initial = sample_device()
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        # Leave room for the CUDA context and allocations owned by native plugins.
        allowance = min(total, LIMIT_MIB - initial - 768)
        if allowance <= 0:
            raise RuntimeError(f"Baseline GPU memory {initial} MiB leaves no safe budget")
        torch.cuda.set_per_process_memory_fraction(allowance / total, device=0)
        self.peak = initial
        self.thread = Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        while not self.done.wait(1):
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if rss > LIMIT_RSS_KIB:
                print(f"Peak host RSS above queue contract: {rss} KiB > {LIMIT_RSS_KIB} KiB", flush=True)
                os._exit(88)
            try:
                used = sample_device()
            except (subprocess.SubprocessError, ValueError, RuntimeError) as error:
                print(f"GPU memory measurement failed: {error}", flush=True)
                os._exit(87)
            self.peak = max(self.peak, used)
            if used >= LIMIT_MIB:
                print(f"GPU memory above queue contract: {used} MiB >= {LIMIT_MIB} MiB", flush=True)
                os._exit(86)

    @contextmanager
    def stage(self, name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.peak = sample_device()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        wall = perf_counter()
        status = "completed"
        details = {}
        try:
            yield details
        except BaseException as error:
            status = "failed"
            details["error"] = repr(error)
            raise
        finally:
            end.record()
            torch.cuda.synchronize()
            self.peak = max(self.peak, sample_device())
            metric = {
                "stage": name,
                "status": status,
                "cuda_elapsed_s": start.elapsed_time(end) / 1000,
                "wall_s": perf_counter() - wall,
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "nvidia_smi_peak_mib": self.peak,
                "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **details,
            }
            print(json.dumps(metric, allow_nan=False), file=self.output, flush=True)
            print(json.dumps(metric, allow_nan=False), flush=True)
            if self.peak >= LIMIT_MIB:
                raise RuntimeError(f"GPU memory limit crossed: {self.peak} MiB")

    def close(self):
        self.done.set()
        if hasattr(self, "thread"):
            self.thread.join(timeout=5)
        self.output.close()


def main():
    parser = ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.request) != args.sha256:
        raise ValueError("Job request hash mismatch")
    request = read_json(args.request, "tennis_s1_request_v1")
    if os.environ.get("GSIR_REQUIRE_COMPILED_PBR") != "1":
        raise ValueError("Use the managed build and queue launcher")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Expected a single CUDA sm_120 device")
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    measurements = Measurements(args.metrics)
    try:
        measurements.start()
        output = Path(request["output"])
        if output.exists():
            raise FileExistsError(output)
        stage = request["stage"]
        if stage == "fixture":
            fixture_job(request, measurements.stage)
        else:
            with measurements.stage(stage) as metric:
                if stage in ("geometry", "material"):
                    metric.update(fit(request))
                elif stage in ("bake", "bake_probe", "bake_join"):
                    model, saved = model_from_checkpoint(request["geometry"])
                    require_completed(saved, "geometry")
                    config = saved["contract"]["config"]["bake"]
                    geometry_sha = saved["geometry_sha256"]
                    metric["gaussians"] = len(model.get_xyz)
                    if stage == "bake_probe":
                        mode = request["config"]["mode"]
                        if mode not in ("smoke", "benchmark"):
                            raise ValueError("The bake probe is an isolated native-resolution measurement")
                        config = dict(config, resolution=64, cubemap_px=256, sh_height=256)
                    if stage == "bake_probe" and mode == "benchmark":
                        metric.update(probe_native_bake(model, geometry_sha, config, request["limit"], output))
                    elif stage != "bake_join":
                        metric.update(bake_chunk(model, geometry_sha, config, request["start"], request["limit"], output))
                    else:
                        metric.update(join_chunks(request["chunks"], model, geometry_sha, config, output))
                elif stage == "relight":
                    if "floor_receivers" in request:
                        from tennis_s1.floor_irradiance import evaluate_floor_irradiance
                        metric.update(evaluate_floor_irradiance(request))
                    else:
                        metric.update(relight(request))
                elif stage == "shadow_probe":
                    metric.update(probe(request))
                else:
                    raise ValueError(f"Unknown stage {stage}")
                metric["output_bytes"] = (
                    output.stat().st_size if output.is_file()
                    else sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
                )
    finally:
        measurements.close()


if __name__ == "__main__":
    main()
