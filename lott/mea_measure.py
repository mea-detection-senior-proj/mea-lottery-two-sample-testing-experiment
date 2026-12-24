"""Measure observed wall time, summed process-tree resident RAM and scratch usage."""
import argparse
import os
from pathlib import Path
import subprocess
from time import perf_counter, sleep

from .mea import write_json


def _windows_processes():
    import ctypes as ct
    from ctypes import wintypes as wt

    class Entry(ct.Structure):
        _fields_ = [
            ("size", wt.DWORD), ("usage", wt.DWORD), ("pid", wt.DWORD),
            ("heap", ct.c_size_t), ("module", wt.DWORD), ("threads", wt.DWORD),
            ("parent", wt.DWORD), ("priority", wt.LONG), ("flags", wt.DWORD),
            ("name", wt.WCHAR * 260),
        ]

    class Memory(ct.Structure):
        _fields_ = [("size", wt.DWORD), ("faults", wt.DWORD),
                    *[(name, ct.c_size_t) for name in ("peak", "resident", "peak_paged", "paged",
                                                      "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]]

    kernel = ct.windll.kernel32
    snapshot = kernel.CreateToolhelp32Snapshot
    snapshot.restype = wt.HANDLE
    snapshot.argtypes = (wt.DWORD, wt.DWORD)
    first, again = kernel.Process32FirstW, kernel.Process32NextW
    first.argtypes = again.argtypes = (wt.HANDLE, ct.POINTER(Entry))
    close = kernel.CloseHandle
    close.argtypes = (wt.HANDLE,)
    handle = snapshot(2, 0)
    if not handle or handle == ct.c_void_p(-1).value:
        raise OSError("Process snapshot unavailable")
    try:
        entry = Entry()
        entry.size = ct.sizeof(entry)
        found = first(handle, ct.byref(entry))
        parents = {}
        while found:
            parents[entry.pid] = entry.parent
            found = again(handle, ct.byref(entry))
    finally:
        close(handle)
    open_process = kernel.OpenProcess
    open_process.restype = wt.HANDLE
    open_process.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    info = ct.windll.psapi.GetProcessMemoryInfo
    info.argtypes = (wt.HANDLE, ct.POINTER(Memory), wt.DWORD)

    def resident(pid):
        process = open_process(0x1000, False, pid)
        if not process:
            return None
        try:
            memory = Memory()
            memory.size = ct.sizeof(memory)
            if info(process, ct.byref(memory), memory.size):
                return int(memory.resident)
            return None
        finally:
            close(process)

    return parents, resident


def _linux_processes():
    proc = Path("/proc")
    parents, resident = {}, {}
    page_size = os.sysconf("SC_PAGE_SIZE")
    for path in proc.iterdir():
        if not path.name.isdecimal():
            continue
        try:
            stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
            pid = int(path.name)
            parents[pid] = int(stat[1])
            resident[pid] = int(stat[21]) * page_size
        except (OSError, IndexError):
            continue
    return parents, resident.get


def process_tree_sample(root, tracked):
    parents, resident = _windows_processes() if os.name == "nt" else _linux_processes()
    pids = {root} | (tracked & parents.keys())
    while True:
        descendants = {pid for pid, parent in parents.items() if parent in pids}
        if descendants <= pids:
            break
        pids |= descendants
    values = [resident(pid) for pid in pids]
    return pids, sum(value for value in values if value is not None), sum(value is None for value in values)


def scratch_bytes(root):
    total = 0
    for file in root.glob("mea-distance-*/*"):
        try:
            total += file.stat().st_size
        except FileNotFoundError:
            continue
    return total


def measure(command, scratch, *, interval=0.1):
    if interval <= 0 or not scratch.is_dir():
        raise ValueError("Measurement requires a positive interval and an existing private scratch directory")
    if any(scratch.iterdir()):
        raise ValueError("Measurement scratch directory must be empty")
    started = perf_counter()
    process = subprocess.Popen(command)
    ram_peak = disk_peak = samples = missing_max = 0
    tracked = set()
    try:
        while process.poll() is None:
            tracked, ram, missing = process_tree_sample(process.pid, tracked)
            samples += 1
            ram_peak = max(ram_peak, ram)
            disk_peak = max(disk_peak, scratch_bytes(scratch))
            missing_max = max(missing_max, missing)
            sleep(interval)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
    return {
        "command": command, "exit_code": process.returncode, "wall_seconds": perf_counter() - started,
        "sampled_tree_peak_resident_bytes": ram_peak, "sampled_scratch_peak_bytes": disk_peak,
        "samples": samples, "max_processes_missing_in_one_sample": missing_max,
        "sampling_interval_seconds": interval, "scratch_cleaned": not any(scratch.iterdir()),
        "measurement": "sum of resident bytes per sampled process tree; shared pages can be counted more than once",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.output.exists():
        parser.error("A command and a fresh measurement output are required")
    record = measure(command, args.scratch)
    write_json(args.output, record)
    raise SystemExit(record["exit_code"])


if __name__ == "__main__":
    main()
