#!/usr/bin/env python3
"""Read a `kda.py clock` snapshot and check the timed-region clock policy.

The selected device is `selected_device` when visibility resolved it; otherwise
the device matching the probe's physical pci_bus_id is used.
"""

import argparse
import json
import sys


def clock_state(mhz: float) -> str:
    if mhz <= 500:
        return "idle"
    if mhz < 900:
        return "intermediate"
    return "boost"


def pick_device(snapshot: dict, probe: dict | None) -> dict:
    selected = snapshot.get("selected_device")
    if isinstance(selected, dict) and "xcore_mhz" in selected:
        return selected
    bus = None
    if probe:
        bus = (probe.get("selected_device") or {}).get("pci_bus_id")
    if bus:
        for device in snapshot.get("devices", []):
            if device.get("pci_bus_id") == bus:
                return device
    raise SystemExit("clock snapshot has no selected device and no probe match")


def read_clock(path: str, probe: dict | None) -> dict:
    with open(path) as handle:
        snapshot = json.load(handle)
    device = pick_device(snapshot, probe)
    mhz = float(device["xcore_mhz"])
    return {
        "file": path,
        "pci_bus_id": device.get("pci_bus_id"),
        "visibility": device.get("visibility"),
        "xcore_mhz": mhz,
        "xcore_state": clock_state(mhz),
        "timestamp": snapshot.get("timestamp"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--probe", default=None)
    parser.add_argument("--min-mhz", type=float, default=900.0)
    parser.add_argument("--max-spread", type=float, default=10.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    probe = None
    if args.probe:
        with open(args.probe) as handle:
            probe = json.load(handle)
    before = read_clock(args.before, probe)
    after = read_clock(args.after, probe)
    if before["xcore_state"] != "boost" or after["xcore_state"] != "boost":
        raise SystemExit(
            f"clock not in boost: {before['xcore_mhz']} -> {after['xcore_mhz']}")
    spread = abs(after["xcore_mhz"] - before["xcore_mhz"]) / max(
        before["xcore_mhz"], after["xcore_mhz"]) * 100.0
    payload = {
        "clock_before_mhz": before["xcore_mhz"],
        "clock_after_mhz": after["xcore_mhz"],
        "clock_before_state": before["xcore_state"],
        "clock_after_state": after["xcore_state"],
        "clock_spread_pct": spread,
        "clock_before": before,
        "clock_after": after,
        "pass": spread <= args.max_spread,
    }
    text = json.dumps(payload, indent=2) + "\n"
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text)
    print(text, end="")
    if spread > args.max_spread:
        raise SystemExit(
            f"clock spread {spread:.2f}% exceeds {args.max_spread:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
