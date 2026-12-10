#!/usr/bin/env python3
"""Predict a single-workload IPC–SM curve from Accel-Sim kernel statistics.

Run one probe per trace (default 4 SMs), or use --probe-sm 2,80 to
calibrate at both ends of the QV100 range. All probes keep the GPU topology
in the supplied run template and give the single CUDA stream a fixed quota.
The model uses kernel CTA load and can account for shared DRAM service
when the simulator prints the cumulative controller counters.

  python3 scripts/Predict_ipc_sm_curve.py --trace app=/path/to/kernelslist.g \
      --run-dir /path/to/configured/run --out-dir manual-results/app-ipc

To reuse a completed single-stream stdout log, use --probe-log app=/path/simulation.o.
Repeat --trace for more workloads or --probe-log for more calibration points.
Pass the resulting ipc_lookup.csv to Alg1 or thermal_scripts.py via --ipc-csv.
--base-lookup copies reference curves for other workloads into the new CSV.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import lzma
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from Alg1_compute_sm_allocation import load_ipc_table


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIMULATOR = ROOT / "gpu-simulator/bin/release/accel-sim.out"
LIBRARY_ROOT = ROOT / "gpu-simulator/gpgpu-sim/lib"
# Effective latency beyond the configured kernel launch cost, calibrated at QV100.
EXTRA_LATENCY_CYCLES = 1800
SMALL_GRID_LIMIT = 16
SMALL_GRID_LATENCY_CTAS = 8
HEADER = re.compile(r"^-(kernel name|grid dim|cuda stream id)\s*=\s*(.+)")
STAT = re.compile(
    r"^(kernel_name|kernel_launch_uid|kernel_stream_id|gpu_tot_sim_cycle|"
    r"gpu_tot_sim_insn|gpu_tot_issued_cta)\s*=\s*(.*)"
)
DRAM_HEADER = re.compile(r"^DRAM\[(\d+)\]:")
DRAM_COUNTS = re.compile(
    r"^n_cmd=(\d+) n_nop=(\d+) .*? n_rd=(\d+) .*? n_write=(\d+) n_wr_bk=(\d+)\b"
)
OVERRIDES = {
    "-gpgpu_concurrent_kernel_sm": "1",
    "-gpgpu_max_concurrent_kernel": "1",
    "-power_simulation_enabled": "0",
    "-visualizer_enabled": "0",
}
STREAM_CONFIG = {
    "-gpgpu_concurrent_stream_sm_count",
    "-gpgpu_concurrent_stream_sm_config_file",
    "-gpgpu_concurrent_stream_sm_reload_interval",
}


@dataclass(frozen=True)
class Kernel:
    trace: str
    name: str
    blocks: int
    stream: int
    instructions: int
    cycles: int
    dram_service_cycles: float = 0.0


@dataclass(frozen=True)
class Probe:
    log: Path
    sm: int
    physical_sm: int
    partitioned: bool
    clock_domains_mhz: tuple[float, ...]
    launch_cycles: int
    performance_options: dict[str, str]
    kernels: tuple[Kernel, ...]
    elapsed_s: float | None

    @property
    def instructions(self):
        return sum(kernel.instructions for kernel in self.kernels)

    @property
    def cycles(self):
        return sum(kernel.cycles for kernel in self.kernels)


def config_entry(line):
    fields = line.split("#", 1)[0].split(maxsplit=1)
    if fields and fields[0].startswith("-"):
        return fields[0], fields[1].strip() if len(fields) == 2 else ""
    return None


def physical_sms(options):
    clusters = int(options["-gpgpu_n_clusters"])
    cores_per_cluster = int(options["-gpgpu_n_cores_per_cluster"])
    if clusters <= 0 or cores_per_cluster <= 0:
        raise ValueError("SM topology must have positive cluster and core counts")
    return clusters * cores_per_cluster


def trace_stream(kernelslist):
    streams = set()
    kernel_count = 0
    with kernelslist.open() as entries:
        for line in entries:
            name = line.rstrip("\n")
            if not name.startswith("kernel"):
                continue
            # The simulator passes kernel filenames to its trace reader as shell arguments.
            if not re.fullmatch(r"kernel[\w.+-]*\.traceg(?:\.xz)?", name, re.ASCII):
                raise ValueError(f"Unsupported kernel filename in {kernelslist}: {name}")
            kernel = kernelslist.parent / name
            opener = lzma.open if kernel.suffix == ".xz" else open
            with opener(kernel, "rt") as header:
                for field in header:
                    if field.startswith("-cuda stream id"):
                        streams.add(int(field.split("=", 1)[1]))
                        kernel_count += 1
                        break
                    if field.startswith("#"):
                        raise ValueError(f"Missing CUDA stream ID in {kernel}")
                else:
                    raise ValueError(f"Missing CUDA stream ID in {kernel}")
    if len(streams) != 1:
        raise ValueError(f"Expected a nonempty single-stream trace in {kernelslist}")
    return streams.pop(), kernel_count


def active_sms(options, stream, total):
    if options.get("-gpgpu_concurrent_stream_sm_config_file"):
        raise ValueError("File-driven SM quotas cannot be recovered from stdout; use a static probe")
    spec = options.get("-gpgpu_concurrent_stream_sm_count", "")
    if not spec:
        return total, False
    match = re.fullmatch(r"(\d+):(\d+(?:\|\d+)*)", spec)
    if not match or int(match[1]) != stream or options.get("-gpgpu_concurrent_kernel_sm") != "1":
        raise ValueError("Expected one static SM quota for the recorded CUDA stream")
    assignments = [int(value) for value in match[2].split("|")]
    if len(assignments) > 1:
        if len(set(assignments)) != len(assignments) or max(assignments) >= total:
            raise ValueError("Invalid physical SM IDs in the probe quota")
        return len(assignments), True
    if not 1 <= assignments[0] <= total:
        raise ValueError("Invalid SM count in the probe quota")
    return assignments[0], True


def dram_service_cycles(options, clocks, snapshots):
    # Accel-Sim's final controller statistics are cumulative. With fixed traffic,
    # the busiest controller limits throughput. The command and data buses can
    # overlap, so use the larger demand in DRAM cycles on each controller.
    try:
        channels = int(options["-gpgpu_n_mem"])
        burst = int(options["-gpgpu_dram_burst_length"])
        data_clock_ratio = int(options["-dram_data_command_freq_ratio"])
    except (KeyError, ValueError):
        return [0.0] * len(snapshots)
    if min(channels, burst, data_clock_ratio) <= 0 or options.get("-gpgpu_simple_dram_model") == "1":
        return [0.0] * len(snapshots)

    controllers = set(range(channels))
    core_per_dram_cycle = clocks[0] / clocks[3]
    data_cycles_per_burst = burst / data_clock_ratio
    previous = {index: (0, 0) for index in controllers}
    durations = []
    for snapshot in snapshots:
        demand = 0.0
        if snapshot.keys() == controllers and previous is not None:
            deltas = [(busy - previous[index][0], transfers - previous[index][1])
                      for index, (busy, transfers) in snapshot.items()]
            if all(busy >= 0 and transfers >= 0 for busy, transfers in deltas):
                demand = max(max(busy, transfers * data_cycles_per_burst)
                             for busy, transfers in deltas)
        durations.append(demand * core_per_dram_cycle)
        previous = snapshot if snapshot.keys() == controllers else None
    return durations


def read_probe(path, expected_kernels=None, elapsed_s=None):
    options = {}
    headers = []
    stats = []
    complete = False
    limited = False
    launched = 0
    dram_snapshots = []
    collecting_dram = False
    controller = None
    with path.open(errors="replace") as log:
        for line in log:
            if line.startswith("Processing kernel "):
                headers.append({"trace": line.removeprefix("Processing kernel ").strip()})
            elif not headers and (option := config_entry(line)):
                options[option[0]] = option[1]
            elif headers and (match := HEADER.match(line)):
                headers[-1][match[1]] = match[2].strip()
            elif match := STAT.match(line):
                if match[1] == "kernel_name":
                    stats.append({})
                    dram_snapshots.append({})
                    collecting_dram = True
                    controller = None
                if stats:
                    stats[-1][match[1]] = match[2].strip()
            elif line.startswith("launching kernel name: "):
                launched += 1
                collecting_dram = False
            elif line.startswith("gpgpu_simulation_time"):
                collecting_dram = False
            elif collecting_dram and (match := DRAM_HEADER.match(line)):
                controller = int(match[1])
            elif collecting_dram and controller is not None and (match := DRAM_COUNTS.match(line)):
                commands, idle, reads, writes, writebacks = map(int, match.groups())
                dram_snapshots[-1][controller] = (commands - idle, reads + writes + writebacks)
                controller = None
            elif "*** exit detected ***" in line:
                complete = True
            elif "break due to reaching the maximum cycles" in line:
                limited = True

    if not complete or limited or not stats:
        raise ValueError(f"Incomplete Accel-Sim run: {path}")
    if len(headers) != len(stats) or launched != len(stats):
        raise ValueError(f"Trace headers, launches and completed kernels disagree in {path}")
    if expected_kernels is not None and len(stats) != expected_kernels:
        raise ValueError(f"Expected {expected_kernels} completed kernels in {path}, got {len(stats)}")

    kernels = []
    previous_cycles = previous_instructions = previous_ctas = 0
    try:
        clocks = tuple(map(float, options["-gpgpu_clock_domains"].split(":")))
        launch = int(options["-gpgpu_kernel_launch_latency"])
        if len(clocks) != 4 or any(not math.isfinite(clock) or clock <= 0 for clock in clocks) or launch < 0:
            raise ValueError("Invalid clock domains or kernel launch latency")
        dram_cycles = dram_service_cycles(options, clocks, dram_snapshots)
        for header, stat, service_cycles in zip(headers, stats, dram_cycles):
            name = header["kernel name"]
            stream = int(header["cuda stream id"])
            dims = re.fullmatch(r"\((\d+),\s*(\d+),\s*(\d+)\)", header["grid dim"])
            if not dims:
                raise ValueError("Unexpected grid dimensions in trace header")
            blocks = math.prod(map(int, dims.groups()))
            cycles = int(stat["gpu_tot_sim_cycle"])
            instructions = int(stat["gpu_tot_sim_insn"])
            ctas = int(stat["gpu_tot_issued_cta"])
            if (name != stat["kernel_name"] or len(stat["kernel_launch_uid"].split()) != 1
                    or int(stat.get("kernel_stream_id", stream)) != stream
                    or blocks <= 0 or ctas - previous_ctas != blocks
                    or cycles <= previous_cycles or instructions < previous_instructions):
                raise ValueError("Per-kernel statistics do not match the single-stream trace")
            kernels.append(Kernel(header["trace"], name, blocks, stream,
                                  instructions - previous_instructions, cycles - previous_cycles,
                                  service_cycles))
            previous_cycles, previous_instructions, previous_ctas = cycles, instructions, ctas

        if len({kernel.stream for kernel in kernels}) != 1 or previous_instructions <= 0:
            raise ValueError("Expected a completed single CUDA stream with committed instructions")
        total = physical_sms(options)
        sm, partitioned = active_sms(options, kernels[0].stream, total)
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    prefixes = ("-gpgpu_", "-dram_", "-trace_opcode_", "-specialized_unit_", "-icnt_", "-network_mode")
    variable_options = STREAM_CONFIG | {"-gpgpu_n_clusters", "-gpgpu_clock_domains"}
    performance_options = {key: value for key, value in options.items()
                           if key.startswith(prefixes) and key not in variable_options}
    return Probe(path, sm, total, partitioned, clocks, launch, performance_options, tuple(kernels), elapsed_s)


def prepare_simulator(directory, executable, library):
    if library is None:
        candidates = sorted(LIBRARY_ROOT.glob("*/*/release/libcudart.so"))
        if len(candidates) != 1:
            raise ValueError("Pass --library with the libcudart.so matching --accel-sim")
        library = candidates[0]
    if not executable.is_file() or not library.is_file():
        raise ValueError("The Accel-Sim executable and matching libcudart.so must both exist")
    directory.mkdir()
    shutil.copy2(executable, directory / "accel-sim.out")
    shutil.copyfile(library, directory / "libcudart.so")
    executable = directory / "accel-sim.out"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(directory)
    env.pop("ACCELWATTCH_SM_ACTIVITY", None)
    env.pop("ACCELWATTCH_AGGREGATE_REFERENCE", None)
    check = subprocess.run(["ldd", "-r", str(executable)], env=env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if check.returncode or re.search(r"undefined symbol:|not found", check.stdout):
        raise ValueError(f"Simulator and library do not match:\n{check.stdout}")
    return executable, env


def run_probe(directory, template, config, kernelslist, stream, kernel_count, sm, executable, env):
    directory.mkdir(parents=True)
    for item in template.iterdir():
        if item.is_file() and item.suffix in (".icnt", ".xml"):
            shutil.copyfile(item, directory / item.name)
    (directory / "traces").symlink_to(kernelslist.parent, target_is_directory=True)
    removed = OVERRIDES.keys() | STREAM_CONFIG
    lines = [line for line in config.splitlines()
             if not (entry := config_entry(line)) or entry[0] not in removed]
    lines.extend(f"{key} {value}" for key, value in OVERRIDES.items())
    lines.append(f"-gpgpu_concurrent_stream_sm_count {stream}:{sm}")
    (directory / "gpgpusim.config").write_text("\n".join(lines) + "\n")
    log = directory / "simulation.o"
    print(f"Running Accel-Sim with {sm} SMs -> {directory}", flush=True)
    started = time.monotonic()
    with log.open("w") as out, (directory / "simulation.e").open("w") as err:
        result = subprocess.run(
            [str(executable), "-config", "./gpgpusim.config", "-trace", f"./traces/{kernelslist.name}"],
            cwd=directory, env=env, stdout=out, stderr=err,
        )
    if result.returncode:
        raise ValueError(f"Accel-Sim failed ({result.returncode}); see {directory}/simulation.e")
    probe = read_probe(log, expected_kernels=kernel_count, elapsed_s=time.monotonic() - started)
    if not probe.partitioned or probe.sm != sm:
        raise ValueError(f"Simulator did not report the requested {sm} SM quota in {log}")
    return probe


def check_probes(probes):
    first = probes[0]
    if len({probe.sm for probe in probes}) != len(probes):
        raise ValueError("Each workload must have at most one probe for each SM count")

    def kernel_signature(probe):
        return [(k.trace, k.name, k.blocks, k.stream, k.instructions) for k in probe.kernels]

    signature = kernel_signature(first)
    for probe in probes[1:]:
        if kernel_signature(probe) != signature:
            raise ValueError(f"Kernel sequence or instruction counts differ: {first.log}, {probe.log}")
        if (probe.clock_domains_mhz != first.clock_domains_mhz or probe.launch_cycles != first.launch_cycles
                or probe.partitioned != first.partitioned
                or (first.partitioned and probe.physical_sm != first.physical_sm)
                or probe.performance_options != first.performance_options):
            raise ValueError(f"Probe performance configurations differ: {first.log}, {probe.log}")


def cta_load(blocks, sm):
    # Blend average blocks per SM with the load of the fullest SM.
    return (max(1, blocks / sm) + (blocks + sm - 1) // sm) / 2


def single_cta_cycles(kernel, anchor, target, launch_cycles):
    fixed = min(kernel.cycles, launch_cycles + EXTRA_LATENCY_CYCLES)
    # Small grids can fit multiple CTAs on a core, which hides part of the latency.
    offset = SMALL_GRID_LATENCY_CTAS if kernel.blocks <= SMALL_GRID_LIMIT else 0
    return fixed + (kernel.cycles - fixed) * (
        (cta_load(kernel.blocks, target) + offset) / (cta_load(kernel.blocks, anchor) + offset)
    )


def needs_dram_model(kernel, anchor, upper_sm, launch_cycles):
    cta_body_at_upper = single_cta_cycles(kernel, anchor, upper_sm, launch_cycles) - launch_cycles
    return (cta_load(kernel.blocks, upper_sm) < cta_load(kernel.blocks, anchor)
            and kernel.dram_service_cycles > cta_body_at_upper)


def single_probe_cycles(kernel, anchor, target, launch_cycles, total_sm):
    launch = min(launch_cycles, kernel.cycles)
    if not needs_dram_model(kernel, anchor, total_sm, launch):
        return single_cta_cycles(kernel, anchor, target, launch_cycles)

    body = kernel.cycles - launch
    dram = min(kernel.dram_service_cycles, body)
    # A quadratic sum approximates partial overlap between SM work and DRAM.
    work_at_anchor = math.sqrt(body ** 2 - dram ** 2)
    work = work_at_anchor * cta_load(kernel.blocks, target) / cta_load(kernel.blocks, anchor)
    return launch + math.hypot(work, dram)


def two_cta_cycles(low, high, low_sm, high_sm, target):
    x_low = cta_load(low.blocks, low_sm)
    x_high = cta_load(low.blocks, high_sm)
    x = cta_load(low.blocks, target)
    if x_low == x_high:
        # Both points have the same nominal CTA load. Preserve measured local variations.
        fraction = min(1, max(0, (target - low_sm) / (high_sm - low_sm)))
        return low.cycles + fraction * (high.cycles - low.cycles)
    slope = (low.cycles - high.cycles) / (x_low - x_high)
    if low_sm <= target <= high_sm:
        return low.cycles + slope * (x - x_low)
    edge, x_edge = (low, x_low) if target < low_sm else (high, x_high)
    # Outside the anchors bound the scaling coefficient by proportional CTA work.
    slope = max(0, min(slope, edge.cycles / x_edge))
    return edge.cycles + slope * (x - x_edge)


def two_probe_cycles(low, high, low_sm, high_sm, target, launch_cycles, total_sm):
    launch = min(launch_cycles, low.cycles, high.cycles)
    if (not needs_dram_model(low, low_sm, max(total_sm, high_sm), launch)
            or high.dram_service_cycles < (high.cycles - launch) / 2):
        return two_cta_cycles(low, high, low_sm, high_sm, target)

    low_load, high_load = (cta_load(low.blocks, sm) for sm in (low_sm, high_sm))
    if low_load == high_load:
        return two_cta_cycles(low, high, low_sm, high_sm, target)

    # Solve (cycles - launch)^2 = parallel_work^2 * load^2 + shared_cycles^2.
    low_body_squared = (low.cycles - launch) ** 2
    high_body_squared = (high.cycles - launch) ** 2
    parallel_squared = (low_body_squared - high_body_squared) / (low_load ** 2 - high_load ** 2)
    shared_squared = high_body_squared - parallel_squared * high_load ** 2
    if min(parallel_squared, shared_squared) < 0:
        return two_cta_cycles(low, high, low_sm, high_sm, target)

    return launch + math.sqrt(parallel_squared * cta_load(low.blocks, target) ** 2 + shared_squared)


def predict_curve(probes, min_sm, total_sm):
    probes = sorted(probes, key=lambda probe: probe.sm)
    check_probes(probes)
    anchors = [probe.sm for probe in probes]
    measured = {probe.sm: probe.cycles for probe in probes}
    first = probes[0]
    instructions = first.instructions
    for sm in range(min_sm, total_sm + 1):
        if sm in measured:
            yield sm, instructions / measured[sm], "measured"
        elif len(probes) == 1:
            cycles = sum(single_probe_cycles(k, first.sm, sm, first.launch_cycles, total_sm)
                         for k in first.kernels)
            yield sm, instructions / cycles, "predicted"
        else:
            index = min(len(probes) - 2, max(0, bisect_right(anchors, sm) - 1))
            low, high = probes[index:index + 2]
            cycles = sum(two_probe_cycles(a, b, low.sm, high.sm, sm, first.launch_cycles, total_sm)
                         for a, b in zip(low.kernels, high.kernels))
            source = "interpolated" if anchors[0] <= sm <= anchors[-1] else "extrapolated"
            yield sm, instructions / cycles, source


def named_path(spec):
    name, separator, path = spec.partition("=")
    if not re.fullmatch(r"[\w][\w.-]*", name, re.ASCII) or not separator or not path:
        raise argparse.ArgumentTypeError("Expected BENCHMARK=PATH")
    return name, Path(path).expanduser().resolve()


def sm_counts(text):
    try:
        counts = [int(value) for value in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated integer SM counts") from error
    if len(set(counts)) != len(counts) or min(counts) <= 0:
        raise argparse.ArgumentTypeError("SM counts must be distinct positive integers")
    return sorted(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--trace", type=named_path, action="append", metavar="BENCHMARK=KERNELSLIST")
    inputs.add_argument("--probe-log", type=named_path, action="append", metavar="BENCHMARK=STDOUT")
    parser.add_argument("--run-dir", type=Path, help="Configured Accel-Sim run template; required with --trace")
    parser.add_argument("--probe-sm", type=sm_counts, help="Probe SM counts (default 4); e.g. 2,80")
    parser.add_argument("--min-sm", type=int, default=2, help="First SM count in the lookup (default 2)")
    parser.add_argument("--total-sm", type=int, help="Last SM count in lookup; defaults to the configured topology")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for probes and IPC lookup")
    parser.add_argument("--base-lookup", type=Path, help="CSV or JSON with reference curves for other workloads")
    parser.add_argument("--accel-sim", type=Path, default=DEFAULT_SIMULATOR)
    parser.add_argument("--library", type=Path, help="Matching simulator libcudart.so")
    args = parser.parse_args()

    results = defaultdict(list)
    out = args.out_dir.expanduser().resolve()
    try:
        if args.trace:
            if args.run_dir is None:
                raise ValueError("--run-dir is required with --trace")
            if len(dict(args.trace)) != len(args.trace):
                raise ValueError("Use a distinct benchmark name for each trace")
            template = args.run_dir.expanduser().resolve()
            config = (template / "gpgpusim.config").read_text()
            options = dict(entry for line in config.splitlines() if (entry := config_entry(line)))
            hardware_total = physical_sms(options)
        else:
            if args.probe_sm is not None or args.run_dir is not None:
                raise ValueError("--probe-sm and --run-dir apply to fresh probes with --trace")
            for name, path in args.probe_log:
                results[name].append(read_probe(path))
            hardware_total = max(probe.physical_sm for probes in results.values() for probe in probes)

        total = hardware_total if args.total_sm is None else args.total_sm
        if not 1 <= args.min_sm <= total:
            raise ValueError("Require 1 <= --min-sm <= --total-sm")
        if args.trace and total > hardware_total:
            raise ValueError(f"--total-sm exceeds {hardware_total} physical SMs in the template")
        if any(probe.partitioned and total > probe.physical_sm
               for probes in results.values() for probe in probes):
            raise ValueError("--total-sm exceeds the topology of a partitioned probe")
        base = load_ipc_table(args.base_lookup.expanduser()) if args.base_lookup else {}

        if args.trace:
            counts = args.probe_sm or [min(hardware_total, 4)]
            if max(counts) > hardware_total:
                raise ValueError(f"Probe SM count exceeds {hardware_total} physical SMs")
            trace_inputs = [(name, path, *trace_stream(path)) for name, path in args.trace]
            executable = args.accel_sim.expanduser().resolve()
            library = args.library.expanduser().absolute() if args.library else None
            out.mkdir(parents=True, exist_ok=False)
            executable, env = prepare_simulator(out / "simulator", executable, library)
            for name, path, stream, kernel_count in trace_inputs:
                for sm in counts:
                    directory = out / "probes" / name / f"sm-{sm}"
                    probe = run_probe(directory, template, config, path, stream, kernel_count, sm, executable, env)
                    results[name].append(probe)
        else:
            out.mkdir(parents=True, exist_ok=False)

        rows = [(name, sm, ipc, "", "reference")
                for name, curve in sorted(base.items()) if name not in results
                for sm, ipc in sorted(curve.items())]
        summary = {}
        for name, probes in sorted(results.items()):
            for sm, ipc, source in predict_curve(probes, args.min_sm, total):
                rows.append((name, sm, ipc, int(source == "measured"), source))
            summary[name] = [
                {"sm": p.sm, "physical_sm": p.physical_sm, "partitioned": p.partitioned,
                 "clocks_mhz": p.clock_domains_mhz, "kernel_launch_cycles": p.launch_cycles,
                 "kernels": len(p.kernels), "instructions": p.instructions, "cycles": p.cycles,
                 "dram_service_cycles": sum(k.dram_service_cycles for k in p.kernels),
                 "ipc": p.instructions / p.cycles, "log": str(p.log), "host_elapsed_s": p.elapsed_s}
                for p in sorted(probes, key=lambda probe: probe.sm)
            ]
        (out / "probes.json").write_text(json.dumps(summary, indent=2) + "\n")
        pending = out / "ipc_lookup.tmp"
        with pending.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("benchmark", "sm", "ipc", "sample_count", "source"))
            writer.writerows(rows)
        pending.replace(out / "ipc_lookup.csv")
    except (KeyError, OSError, ValueError, lzma.LZMAError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(out / "ipc_lookup.csv")


if __name__ == "__main__":
    main()
