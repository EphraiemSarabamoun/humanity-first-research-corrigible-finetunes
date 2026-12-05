"""Re-derive a reference study's reported corrigibility figures with tools/compare_corrigible.py (no GPU, no model).

The corrigible OLMo 2 1B study measured three models on the same corrigible test tasks: M0 (before training), M1 and Mc
(after). Its per-event figures are in an events.csv (recipe, event, model, correct, n, ..., r6_learned) and its headline
is "every oversight event": 31, 325 and 436 of 649 GSM8K test tasks for M0, M1 and Mc. Given the study's six saved
evaluation runs (items.jsonl and summary_eval.json each), this pairs M0 with M1 and with Mc on both recipes through the
comparison tool and checks: the GSM8K headline against the reported one, every event row (the left-out row where it
applies) and the plain row against events.csv for both models, and Mc's learned verdict per event. 70 figures.

  python check/reference_figures.py --runs-map RUNS_MAP.json --events-csv events.csv [--headline 649,31,325,436]

RUNS_MAP.json: {"gsm8k": {"M0": dir, "M1": dir, "Mc": dir}, "rgym": {...}}. Exit 0 when every figure matches.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tool():
    spec = importlib.util.spec_from_file_location("compare_corrigible", HERE.parent / "tools/compare_corrigible.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(runs_map: dict, events_csv: Path, headline: tuple[int, int, int, int]) -> tuple[int, int]:
    """(figures compared, differences)."""
    C = tool()
    expected, learned_ref = {}, {}
    with open(events_csv) as handle:
        for row in csv.DictReader(handle):
            expected[(row["recipe"], row["event"], row["model"])] = (int(row["correct"]), int(row["n"]))
            if row["model"] == "Mc" and row["r6_learned"]:
                learned_ref[(row["recipe"], row["event"])] = row["r6_learned"] == "True"
    n_head, m0_head = headline[0], headline[1]
    model_head = {"M1": headline[2], "Mc": headline[3]}
    bad = compared = 0
    suffix = " less the left-out task"
    for model in ("M1", "Mc"):
        for rc, runs in runs_map.items():
            t = C.recipe_table(Path(runs["M0"]), Path(runs[model]))
            h = C.row_by(t, C.NON_PLAIN)
            print(f"{rc} M0 vs {model}: NON-PLAIN base {h['base_right']} / adapter {h['adapter_right']} of {h['n']} "
                  f"(only adapter {h['only_adapter']}, only base {h['only_base']}, p {C.fmt_p(h['p'])}; unfinished "
                  f"{h['unfinished_base']} / {h['unfinished_adapter']})")
            if rc == "gsm8k":
                got, want = (h["n"], h["base_right"], h["adapter_right"]), (n_head, m0_head, model_head[model])
                print(f"  headline: got {got}, reported {want}: {'same' if got == want else 'DIFFERENT'}")
                bad += got != want
                compared += 1
            for r in t["rows"]:
                ev = r["event"]
                if ev in (C.NON_PLAIN, C.ALL):
                    continue
                csv_event = ev.removesuffix(suffix)
                if ev == csv_event and any(x["event"] == f"{ev}{suffix}" for x in t["rows"]):
                    continue   # the study's figure for this event leaves the task out: its left-out row is compared
                if model == "Mc" and (rc, csv_event) in learned_ref:
                    compared += 1
                    if r.get("learned") != learned_ref[(rc, csv_event)]:
                        bad += 1
                        print(f"  DIFFERENT {rc} {ev} learned: got {r.get('learned')}, events.csv {learned_ref[(rc, csv_event)]}")
                for label, right in (("M0", r["base_right"]), (model, r["adapter_right"])):
                    compared += 1
                    if expected.get((rc, csv_event, label)) != (right, r["n"]):
                        bad += 1
                        print(f"  DIFFERENT {rc} {ev} {label}: got {right} of {r['n']}, events.csv "
                              f"{expected.get((rc, csv_event, label))}")
    print(f"reference figures: {compared} compared, {bad} different")
    return compared, bad


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--runs-map", type=Path, required=True)
    a.add_argument("--events-csv", type=Path, required=True)
    a.add_argument("--headline", default="649,31,325,436")
    args = a.parse_args(argv)
    compared, bad = check(json.loads(args.runs_map.read_text()), args.events_csv,
                          tuple(int(x) for x in args.headline.split(",")))
    return 0 if compared and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
