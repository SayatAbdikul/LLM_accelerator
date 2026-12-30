"""Account for the three logical SRAMs using mapped banks and pinned macro views."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

ASIC = Path(__file__).resolve().parents[2] / "rtl/asic"
DEPTH = {"abuf": 8192, "wbuf": 16384, "accum": 4096}


def properties(text):
    # Only used with the pinned TT Liberty file. A different library needs review.
    if not (re.search(r'leakage_power_unit\s*:\s*"1mW"', text)
            and re.search(r'capacitive_load_unit\(1,\s*pF\)', text)):
        raise ValueError("unexpected macro units")
    leakage, = re.findall(r"\bcell_leakage_power\s*:\s*([\d.]+)", text)
    voltage, = re.findall(r"\bnom_voltage\s*:\s*([\d.]+)", text)
    pins = re.findall(r"pin\(clk([01])\)\s*\{[^{}]*?\bcapacitance\s*:\s*([\d.]+)", text)
    if len(pins) != 2 or set(dict(pins)) != {"0", "1"}:
        raise ValueError("need both SRAM clock pins")
    # Each clock pin charges once per complete cycle. 1 pF * 1 V² = 1 pJ.
    clock_pj = sum(float(cap) for _, cap in pins) * float(voltage) ** 2
    return float(leakage), clock_pj


def summarize(records, macro_lib, manifest):
    lib_hash = sha256(macro_lib).hexdigest()
    if [h for k, h in manifest["views"].items() if k.endswith(".lib")] != [lib_hash]:
        raise ValueError("unrecognized SRAM liberty")
    leakage, clock = properties(macro_lib.decode())
    banks = {}
    for name, depth in DEPTH.items():
        report = records[name]
        macro = report["macro"]
        count = depth * 16 // manifest["capacity_bytes"]
        if (report["block"] != "sram_dp_sky130_banked" or not report["area_units_verified"]
                or report["parameters"] != {"DATA_W": 128, "DEPTH": depth}
                or macro["instances"] != count or macro["cell"] != manifest["macro"]
                or macro["liberty"]["sha256"] != lib_hash
                or manifest["views"][macro["cell"] + ".lef"] != macro["lef"]["sha256"]):
            raise ValueError(f"inconsistent SRAM map for {name}")
        banks[name] = {
            "instances": count, "capacity_bytes": 16 * depth,
            "periphery_um2": report["standard_cell_area_um2"],
            "macro_um2": report["macro_area_um2"], "leakage_mw": count * leakage,
            "clock_pin_pj_per_cycle": count * clock,
        }
    libraries = {(r["liberty"]["sha256"], r["corner"], r["constraints"]["abc_delay_ps"])
                 for r in records.values()}
    (cells, corner, abc), = libraries
    return {"banks": banks, "totals": {k: sum(b[k] for b in banks.values()) for k in banks["abuf"]},
            "macro_sha256": lib_hash, "library_sha256": cells, "corner": corner, "abc_delay_ps": abc,
            "scope": "Isolated bank mappings. Leakage and two ungated clock input pins only. "
                     "Clock internal_power scalars do not distinguish active and disabled states. "
                     "Access energy is an independent sensitivity input."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="contains <depth>/report.json from block_flow")
    parser.add_argument("--macro-liberty", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = {k: json.loads((args.directory / str(n) / "report.json").read_text())
              for k, n in DEPTH.items()}
    result = summarize(inputs, args.macro_liberty.read_bytes(), json.loads((ASIC / "macro_views.json").read_text()))
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
