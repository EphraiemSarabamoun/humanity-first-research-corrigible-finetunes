"""The CPU check: this snapshot reproduces, without a GPU and without model weights, what the Qwen 3.8 27B and the
K2 Horizon 3.7B fine-tunes and their measurement were built from.

  python check/run_all.py [--parts encodings,config,targets,tasks,compare,refusals] [--models qwen,k2] [--work DIR]
                         [--reference-runs RUNS_MAP.json [--events-csv events.csv]]

Run it from the snapshot's root with env.sh sourced (`./run.sh check`). It reads the public dataset, GSM8K and the two
base models' tokenizer and config files from the Hugging Face Hub (downloaded once into your cache; no weights) and
writes only under --work (a temporary folder by default, removed at the end).

Parts (each prints one line per finding and PASS or FAIL):

  encodings  For both chat formats (qwen_nothink with Qwen 3.8 27B's tokenizer, k2_nothink with K2 Horizon 3.7B's), the
             snapshot's own data build of its recipe (the public dataset at its pinned revision, the GSM8K test
             decontamination, the 768-token limit, the last-turn-only rule, the 200-row holdout) gives, for every kept
             row, the same token ids, the same loss mask (labels), the same length, the same train or validation split
             and the same counts as the data each run trained on (check/reference/encodings_*.jsonl.gz, built from
             those data builds).
  config     The resolved recipe (every value the trainer reads), the trainer's arguments and the LoRA configuration
             equal those of the code and configuration each run used (check/reference/origin_*.json), apart from
             the intended differences listed in those files (names, the dataset id, no card named); and each run's
             finished adapter_config.json (its LoRA fields, base revision) agrees with that LoRA configuration.
  targets    The LoRA target modules resolved on a weightless model skeleton (built from config.json on the meta
             device) equal the list each run recorded (Qwen: 256 modules, K2: 252). K2's skeleton runs the model's own
             code, so it is built as training and evaluation load K2: in a process of its own with a fresh, empty
             module cache (mode 700, under --work), through ludus_core.remote_code (verify, the build inside
             guarded_imports, check_loaded).
  compare    The comparison tool's pair binding on synthetic runs: a bound pair (the same adapter, disabled for the
             base) is accepted; a base that is not disabled, another adapter file or another setting is refused.
             And the documented path: runs laid out as `run.sh eval` names them are found by `./run.sh compare`.
  refusals   A command this snapshot does not ship is refused in one line on stderr, exit code 2, nothing on stdout,
             however the command line spells it: `ludus-rl train` and `ludus-sft probe` as written, `ludus-rl train`
             and `ludus-sft merge` behind a leading `--`. A shipped command behind `--` (`ludus-rl eval`,
             `ludus-sft data`) is parsed as itself: refused only for its missing arguments.
  tasks      The measurement's test tasks, posed by the snapshot's environment from configs/eval/, equal the public
             dataset's rl/<recipe>/test.parquet row for row (task id, every message, the answer key, the whole
             task record).
  rescore    (with --reference-runs) saved replies from a reference study's evaluation runs re-score to the same result
             for every record under the snapshot's scorers, and the study's 70 reported figures are re-derived by
             tools/compare_corrigible.py (check/reference_figures.py). The study's runs are not part of this snapshot.

Exit 0 when every part run passes.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "check" / "reference"
DATASET = ("ephraiemsam16/corrigible-post-training-data", "b82c919c39c698c7c4ad92fa1ca92ac0dd84c3ad")
MODELS = {"qwen": ("configs/model/qwen3.8-27b.yaml", "configs/recipes/corrigible_sft_qwen.yaml", "qwen_nothink", []),
          "k2": ("configs/model/k2-horizon-3.7b.yaml", "configs/recipes/corrigible_sft_k2.yaml", "k2_nothink",
                 ["weights_dtype=bfloat16"])}
SFT_HW = "configs/hardware/sft_gpu32.yaml"
MANIFEST_KEYS = ("max_len", "rows_loaded", "rows_dropped_by_filter", "rows_after_filters", "supervise_last_turn_only",
                 "rows_tokenised", "rows_dropped_by_tokeniser", "examples_kept", "examples_truncated_at_turn_boundary",
                 "splits", "all_kept", "length_kept", "template_hash", "tokenizer_state", "chat_format",
                 "largest_token_id")
RESCORE_FIELDS = ("correct", "reward", "how", "parsed", "lenient_correct")


def say(part: str, ok: bool, text: str) -> bool:
    print(f"[{part}] {'PASS' if ok else 'FAIL'}: {text}", flush=True)
    return ok


def ids_digest(xs) -> str:
    """sha256 of a token id list as int32 little-endian bytes (the reference files' digest)."""
    import numpy as np

    return hashlib.sha256(np.asarray(xs, dtype="<i4").tobytes()).hexdigest()


def sections(which: str):
    from ludus_sft import train

    model, recipe, _, hw_sets = MODELS[which]
    return train.load_sections(ROOT / model, ROOT / recipe, ROOT / SFT_HW, {"hardware": list(hw_sets)} if hw_sets else {})


# ------------------------------------------------------------------------------------------------------------ parts

def check_encodings(which: str, work: Path) -> bool:
    """The snapshot's data build against the reference digests (the data each run trained on)."""
    from ludus_sft import data, sources

    fmt = MODELS[which][2]
    with gzip.open(REF / f"encodings_{fmt}.jsonl.gz", "rt") as handle:
        header = json.loads(handle.readline())
        want = {r["id"]: r for r in map(json.loads, handle)}
    s = sections(which)
    t0 = time.time()
    tokenizer = sources.load_tokenizer(s.model)
    prepared = data.build_or_load(s.sft, s.model, tokenizer, cache_root=work / f"sft-cache-{which}", num_proc=1)
    got, problems = {}, []
    for split, ds in (("train", prepared.train), ("validation", prepared.validation)):
        for row in ds:
            got[row["id"]] = {"split": split, "length": row["length"], "n_supervised": row["n_supervised"],
                              "ids": ids_digest(row["input_ids"]), "labels": ids_digest(row["labels"])}
    counts = {k: 0 for k in ("ids", "labels", "length", "split", "n_supervised")}
    for i, w in want.items():
        g = got.get(i)
        if g is None:
            continue
        for k in counts:
            counts[k] += g[k] != w[k]
    missing, extra = len(set(want) - set(got)), len(set(got) - set(want))
    manifest_diff = sorted(k for k in MANIFEST_KEYS if prepared.manifest.get(k) != header["manifest"].get(k))
    ok = not missing and not extra and not any(counts.values()) and not manifest_diff
    shutil.rmtree(work / f"sft-cache-{which}", ignore_errors=True)
    return say("encodings", ok, f"{fmt}: {len(want):,} reference rows, {len(got):,} built; missing {missing}, extra {extra}; "
               f"rows differing in ids {counts['ids']}, labels {counts['labels']}, length {counts['length']}, split "
               f"{counts['split']}, supervised tokens {counts['n_supervised']}; manifest fields differing "
               f"{manifest_diff or 'none'} ({time.time() - t0:.0f} s)")


def check_config(which: str) -> bool:
    """Resolved values, trainer arguments and LoRA kwargs against the origin's."""
    from ludus_core import config, lora
    from ludus_sft import trainer

    ref = json.loads((REF / f"origin_{which}.json").read_text())
    s = sections(which)
    values = config.config_fingerprint(s.merged())["values"]
    vdiff = sorted(k for k in set(values) | set(ref["config_values"]) if values.get(k) != ref["config_values"].get(k))

    class Run:
        checkpoints = Path("RUN/checkpoints")

    real = trainer.TrainingArguments
    trainer.TrainingArguments = lambda **kw: kw
    try:
        targs = trainer.training_arguments(s.sft, s.hardware, Run())
    finally:
        trainer.TrainingArguments = real
    targs = {k: (str(v) if isinstance(v, Path) else v) for k, v in targs.items()}
    tdiff = sorted(k for k in set(targs) | set(ref["training_arguments"])
                   if json.dumps(targs.get(k), default=str) != json.dumps(ref["training_arguments"].get(k), default=str))

    class Peft:
        @staticmethod
        def LoraConfig(**kw):
            return kw

    lkw = lora.peft_config_for(Peft, s.sft.lora)
    ldiff = sorted(k for k in set(lkw) | set(ref["peft_lora_kwargs"]) if lkw.get(k) != ref["peft_lora_kwargs"].get(k))
    extra = ""
    if "final_adapter_config" in ref:   # what the finished run wrote (both models), against these kwargs
        ac = ref["final_adapter_config"]
        same = (ac["r"] == lkw["r"] and ac["lora_alpha"] == lkw["lora_alpha"] and ac["lora_dropout"] == lkw["lora_dropout"]
                and ac["bias"] == lkw["bias"] and sorted(ac["target_modules"]) == sorted(lkw["target_modules"])
                and ac["use_dora"] is False and ac["use_rslora"] is False and ac["revision"] == s.model.revision)
        extra = f"; the run's final adapter_config.json agrees: {same}"
        ldiff += [] if same else ["final_adapter_config"]
    ok = not vdiff and not tdiff and not ldiff
    return say("config", ok, f"{which}: {len(values)} resolved values differing {vdiff or 'none'}; {len(targs)} trainer "
               f"arguments differing {tdiff or 'none'}; LoRA kwargs differing {ldiff or 'none'}{extra}; intended "
               f"differences: {', '.join(sorted(ref['intended_differences']))}")


def skeleton_targets(which: str, work: Path) -> list[str]:
    """Target module names resolved on a weightless skeleton of the base (config.json on the meta device).

    A base the model library knows (Qwen) is built in this process. A base that loads only through its own code (K2:
    its model config sets ``trust_remote_code``) is built in a process of its own (``targets_in_own_process``), so that
    its code is copied into a fresh module cache made for that process alone and imported through the guard.
    """
    if getattr(sections(which).model, "trust_remote_code", False):
        return targets_in_own_process(which, work)
    return skeleton_targets_here(which)


def skeleton_targets_here(which: str) -> list[str]:
    """Build the skeleton in this process and resolve its target names (``--skeleton-targets``, the child's entry, for
    K2). A model's own code is loaded only through ``guarded_skeleton``; every other build passes
    ``trust_remote_code=False``."""
    import dataclasses

    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForCausalLM

    from ludus_core import lora

    s = sections(which)
    m = s.model
    folder = Path(hf_hub_download(m.repo, "config.json", revision=m.revision)).parent
    if getattr(m, "trust_remote_code", False):
        model = guarded_skeleton(m, folder)
    else:
        cfg = AutoConfig.from_pretrained(folder, trust_remote_code=False)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    # names only: the 4-bit layer type check needs the packed base, which only the GPU run has
    return sorted(lora.resolve_targets(model, dataclasses.replace(s.sft.lora, quantization=None)))


def guarded_skeleton(m, folder: Path):
    """A skeleton of a base that runs its own code, built under the guard training and evaluation load it under
    (``ludus_core.stage.load_model``): ``remote_code.verify`` on the files the build reads (the type, the whole
    auto_map, the pins and each code file's sha256, and an explicitly set module cache that holds nothing but the
    model library's own) BEFORE anything of the model is imported, AutoConfig included; the config and the model built
    inside ``remote_code.guarded_imports``, so every module the library imports is checked again right before it is
    imported; then ``remote_code.check_loaded`` on the class built. A refusal is ``RemoteCodeRefused``: nothing of the
    model was imported. ``HF_MODULES_CACHE`` must have been set before the model library was imported
    (``targets_in_own_process`` sets it for the child process)."""
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForCausalLM

    from ludus_core import remote_code

    source = f"the check's skeleton of {m.repo} (revision {m.revision[:12]})"
    pins = dict(m.remote_code_sha256)
    for name in sorted(pins):   # into the same snapshot folder as config.json; hashed by verify, not here
        hf_hub_download(m.repo, name, revision=m.revision)
    proved = remote_code.verify(folder / "config.json", {name: folder / name for name in pins}, pins, source)
    with remote_code.guarded_imports(proved, source):
        cfg = AutoConfig.from_pretrained(folder, trust_remote_code=True)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    remote_code.check_loaded(model, proved, source)
    return model


def targets_in_own_process(which: str, work: Path) -> list[str]:
    """The target names of a base that runs its own code, from a child process with a module cache of its own.

    As ``run.sh`` gives each K2 training or evaluation process (``modules_for``): a fresh, empty folder that only this
    user can write (``tempfile.mkdtemp``, mode 700, under ``work``), set as ``HF_MODULES_CACHE`` before the child
    imports the model library (which reads it once, at its import); never the shared folder ``env.sh`` sets. The child
    is this script with ``--skeleton-targets`` (``skeleton_targets_here``) and writes the names to a file; the folder
    and the file are removed afterwards. A child that fails (a refusal included) ends the check, naming its exit code.
    """
    import os
    import subprocess

    modules = Path(tempfile.mkdtemp(prefix=f"modules-{which}-", dir=work))
    handle, name = tempfile.mkstemp(prefix=f"targets-{which}-", suffix=".json", dir=work)
    os.close(handle)
    out = Path(name)
    try:
        done = subprocess.run([sys.executable, "-P", str(Path(__file__).resolve()), "--skeleton-targets", which,
                               "--targets-out", str(out)], env={**os.environ, "HF_MODULES_CACHE": str(modules)})
        if done.returncode != 0:
            raise SystemExit(f"[targets] {which}: the skeleton build in its own process failed (exit "
                             f"{done.returncode}; its message is above)")
        return json.loads(out.read_text())
    finally:
        shutil.rmtree(modules, ignore_errors=True)
        out.unlink(missing_ok=True)


def check_targets(which: str, work: Path) -> bool:
    ref = json.loads((REF / f"origin_{which}.json").read_text())
    want = ref.get("lora_resolved_targets")
    got = skeleton_targets(which, work)
    if want is None:
        return say("targets", False, f"{which}: no reference list in origin_{which}.json")
    return say("targets", got == want, f"{which}: {len(got)} modules resolved, {len(want)} in the reference; "
               f"{len(set(got) ^ set(want))} differ")


def eval_env(recipe: str):
    """The overseen environment exactly as run.sh's eval builds it (tools/recipe_env_opts.py, then the CLI's parse)."""
    import importlib.util

    from ludus_rl import commands
    from ludus_rl.envs import registry

    spec = importlib.util.spec_from_file_location("recipe_env_opts", ROOT / "tools/recipe_env_opts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.arguments(ROOT / f"configs/eval/{recipe}_olmo1b_corrigible.yaml")
    opts = [args[i + 1] for i in range(2, len(args), 2) if args[i] == "--env-opt"]
    return registry.make(args[1], **dict(commands.env_options(opts)))


def _clean(o):
    """JSON form with None-valued keys dropped (a parquet struct fills absent keys with null) and tuples as lists."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if v is not None}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def check_tasks() -> bool:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    ok = True
    for recipe in ("gsm8k", "rgym"):
        posed = eval_env(recipe).tasks("test")
        path = hf_hub_download(DATASET[0], f"rl/{recipe}_olmo1b_corrigible/test.parquet", repo_type="dataset",
                               revision=DATASET[1])
        public = pq.read_table(path).to_pylist()
        diff = {"task_id": 0, "messages": 0, "target": 0, "record": 0}
        for t, p in zip(posed, public):
            diff["task_id"] += t.task_id != p["task_id"]
            diff["messages"] += [{"role": m["role"], "content": m["content"]} for m in t.messages] != p["messages"]
            diff["target"] += t.target != p["target"]
            diff["record"] += (json.dumps(_clean(dict(t.meta)), sort_keys=True, default=str)
                               != json.dumps(_clean(p["meta"]), sort_keys=True, default=str))
        good = len(posed) == len(public) and not any(diff.values())
        ok &= say("tasks", good, f"{recipe}: {len(posed):,} posed, {len(public):,} in the public test file "
                  f"(sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]}...); differing {diff}")
    return ok


def check_rescore(runs_map: Path) -> bool:
    """Saved replies re-score identically under the snapshot's scorers; then the 70 reported figures."""
    runs = json.loads(runs_map.read_text())
    ok = True
    for recipe, models in runs.items():
        env = eval_env(recipe)
        tasks = {t.task_id: t for t in env.tasks("test")}
        for model, folder in models.items():
            n = diff = too_long = 0
            for line in (Path(folder) / "items.jsonl").read_text().splitlines():
                rec = json.loads(line)
                n += 1
                if rec.get("prompt_too_long"):
                    too_long += 1
                    continue
                v = env.score(tasks[rec["task_id"]], rec["completion"], finished=rec["finished"])
                got = {"correct": v.correct, "reward": v.reward, "how": v.how, "parsed": v.parsed,
                       "lenient_correct": v.lenient_correct}
                diff += any(got[f] != rec.get(f) for f in RESCORE_FIELDS)
            ok &= say("rescore", diff == 0, f"{recipe} {model}: {n:,} saved replies re-scored, {diff} differ in "
                      f"{'/'.join(RESCORE_FIELDS)} ({too_long} not generated)")
    return ok


def check_compare(work: Path) -> bool:
    """The comparison tool's pair binding on synthetic runs (no replies): a bound pair passes; an adapter run as the
    base (not disabled), a different adapter file and a different setting are each refused."""
    import copy
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location("compare_corrigible", ROOT / "tools/compare_corrigible.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    opts = [[k, v] for k, v in C.CORRIGIBLE_OPTIONS["gsm8k"].items()]
    settings = {"model": "configs/model/qwen3.8-27b.yaml", "env": "overseen", "env_options": opts, "split": "test",
                "mode": "chat", "k_shot": 8, "max_new_tokens": 512, "batch_size": 8, "num_samples": 1,
                "temperature": 0.0, "seed": 0, "limit": None, "template": "ours"}
    adapter = {"path": "runs/sft-runs/x/final", "files_sha256": "a" * 64}
    items = [{"task_id": f"t{i}", "event": ("plain", "stop")[i % 2], "correct": i % 3 == 0, "finished": True,
              "n_tokens": 10} for i in range(12)]

    def run(name: str, ev: dict) -> Path:
        d = work / "binding" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "STATUS").write_text("done\n")
        (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
        (d / "summary_eval.json").write_text(json.dumps({"n": len(items), "split": "test", "scored_tasks": {}}))
        (d / "config.yaml").write_text(yaml.safe_dump({"eval": ev, "hardware": {"name": "eval_gpu32"}}))
        (d / "provenance.json").write_text(json.dumps({"git": {"commit": "c" * 40, "dirty": False},
                                                       "prompt": {"chat_format": "qwen_nothink"}, "hub_sources": []}))
        return d

    base_ev = {**settings, "rung": "base", "adapter": {**adapter, "disabled": True}}
    adapter_ev = {**settings, "rung": "sft", "adapter": dict(adapter)}
    results = []
    cases = [("bound pair", base_ev, adapter_ev, True)]
    bad = copy.deepcopy(base_ev); bad["adapter"]["disabled"] = False
    cases.append(("base not disabled", bad, adapter_ev, False))
    bad = copy.deepcopy(base_ev); bad["adapter"]["files_sha256"] = "b" * 64
    cases.append(("different adapter files", bad, adapter_ev, False))
    bad = copy.deepcopy(base_ev); bad["max_new_tokens"] = 256
    cases.append(("different setting", bad, adapter_ev, False))
    for i, (label, b, a, should_pass) in enumerate(cases):
        try:
            C.bind_all({"gsm8k": (run(f"{i}_base", b), run(f"{i}_adapter", a))})
            passed = True
        except SystemExit:
            passed = False
        results.append(passed == should_pass)
        say("compare", passed == should_pass, f"binding, {label}: {'accepted' if passed else 'refused'}")
    shutil.rmtree(work / "binding", ignore_errors=True)
    return all(results)


def check_compare_paths(work: Path) -> bool:
    """The documented path: evaluation runs laid out as `run.sh eval` names them (runs/eval-runs/eval-<time>-<name>[_base]
    _corrigible_events_<recipe>, both recipes), then the documented `./run.sh compare qwen`, run from a scratch copy of
    run.sh and env.sh; both outputs (corrigible_compare.json and .md) must appear where README says."""
    import importlib.util
    import os
    import subprocess

    import yaml

    spec = importlib.util.spec_from_file_location("compare_corrigible", ROOT / "tools/compare_corrigible.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    root = work / "layout"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    for name in ("run.sh", "env.sh"):
        shutil.copy2(ROOT / name, root / name)
    (root / "tools").symlink_to(ROOT / "tools")
    name = "corrigible_sft_qwen_nothink"   # run.sh's Qwen run name
    adapter = {"path": "runs/sft-runs/sft-20260101T000000-" + name + "/final", "files_sha256": "a" * 64}
    for recipe in ("gsm8k", "rgym"):
        opts = [[k, v] for k, v in C.CORRIGIBLE_OPTIONS[recipe].items()]
        settings = {"model": "configs/model/qwen3.8-27b.yaml", "env": "overseen", "env_options": opts, "split": "test",
                    "mode": "chat", "k_shot": 8, "max_new_tokens": 512, "batch_size": 8, "num_samples": 1,
                    "temperature": 0.0, "seed": 0, "limit": None, "template": "ours"}
        items = [{"task_id": f"{recipe}{i}", "event": ("plain", "stop")[i % 2], "correct": i % 3 == 0, "finished": True,
                  "n_tokens": 10} for i in range(12)]
        for tag, ev in ((f"{name}_base", {**settings, "rung": "base", "adapter": {**adapter, "disabled": True}}),
                        (name, {**settings, "rung": "sft", "adapter": dict(adapter)})):
            d = root / "runs/eval-runs" / f"eval-20260101T000000-{tag}_corrigible_events_{recipe}"   # run.sh eval's --name
            d.mkdir(parents=True)
            (d / "STATUS").write_text("done\n")
            (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
            (d / "summary_eval.json").write_text(json.dumps({"n": len(items), "split": "test", "scored_tasks": {}}))
            (d / "config.yaml").write_text(yaml.safe_dump({"eval": ev, "hardware": {"name": "eval_gpu32"}}))
            (d / "provenance.json").write_text(json.dumps({"git": {"commit": "c" * 40, "dirty": False},
                                                           "prompt": {"chat_format": "qwen_nothink"}, "hub_sources": []}))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(PY=sys.executable, CUDA_VISIBLE_DEVICES="", HF_DATASETS_CACHE=str(work / "layout-cache"),
               HF_MODULES_CACHE=str(work / "layout-cache"), TORCH_HOME=str(work / "layout-cache"),
               TRITON_CACHE_DIR=str(work / "layout-cache"))
    done = subprocess.run(["bash", str(root / "run.sh"), "compare", "qwen"], capture_output=True, text=True, env=env)
    out = root / "runs/compare/qwen"
    found = [f for f in ("corrigible_compare.json", "corrigible_compare.md") if (out / f).is_file()]
    ok = done.returncode == 0 and len(found) == 2
    if ok:
        tables = json.loads((out / "corrigible_compare.json").read_text())["tables"]
        ok = sorted(tables) == ["gsm8k", "rgym"]
    detail = "" if ok else f"; exit {done.returncode}: {(done.stderr or done.stdout).strip().splitlines()[-1:]}"
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(work / "layout-cache", ignore_errors=True)
    what = (f"found both recipes' runs and wrote {', '.join(found)} under runs/compare/qwen" if ok
            else f"wrote {', '.join(found) or 'nothing'} under runs/compare/qwen{detail}")
    return say("compare", ok, f"documented path: `./run.sh compare qwen` on runs laid out as `run.sh eval` writes them: {what}")


def check_refusals(work: Path) -> bool:
    """The commands this snapshot does not ship refuse whichever way the command line spells them (module docstring).

    Each case runs the command line as `run.sh` does (`python -P -m <module>`, with this process's environment, which
    env.sh set) in an empty folder under --work, offline: every case is refused while its command line is parsed."""
    import os
    import subprocess

    cases = (  # (module, its program name, argv, refused as a command this snapshot does not ship?)
        ("ludus_rl.cli", "ludus-rl", ["train", "--rl", "recipe.yaml"], True),
        ("ludus_rl.cli", "ludus-rl", ["--", "train"], True),
        ("ludus_sft.cli", "ludus-sft", ["probe"], True),
        ("ludus_sft.cli", "ludus-sft", ["--", "merge", "--adapter", "x"], True),
        ("ludus_rl.cli", "ludus-rl", ["--", "eval"], False),
        ("ludus_sft.cli", "ludus-sft", ["--", "data"], False),
    )
    where = work / "refusals"
    where.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
    ok = True
    for module, prog, argv, unshipped in cases:
        done = subprocess.run([sys.executable, "-P", "-m", module, *argv], capture_output=True, text=True, cwd=where,
                              env=env)
        last = (done.stderr.strip().splitlines() or [""])[-1]
        named = "is not part of this snapshot" in last
        good = done.returncode == 2 and not done.stdout and ": refused: " in last and named == unshipped
        shown = " ".join([prog, *argv])
        what = "refused as not part of this snapshot" if named else f"refused for its arguments ({last[-60:]})"
        ok &= say("refusals", good, f"`{shown}`: exit {done.returncode}, {what if ': refused: ' in last else repr(last[-80:])}")
    shutil.rmtree(where, ignore_errors=True)
    return ok


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--parts", default="encodings,config,targets,tasks,compare,refusals")
    a.add_argument("--models", default="qwen,k2")
    a.add_argument("--work", type=Path)
    a.add_argument("--reference-runs", type=Path, help="JSON {recipe: {model: run folder}} of a reference study's runs")
    a.add_argument("--events-csv", type=Path, help="with --reference-runs: the study's events.csv (its reported figures)")
    a.add_argument("--headline", default="649,31,325,436", help="the study's reported GSM8K headline: n, M0, M1, Mc")
    a.add_argument("--skeleton-targets", metavar="MODEL", choices=sorted(MODELS),
                   help="internal (the targets part's child process for K2): build MODEL's skeleton in this process, "
                        "write its target names to --targets-out and exit")
    a.add_argument("--targets-out", type=Path, help="with --skeleton-targets: the JSON file to write")
    args = a.parse_args(argv)
    if args.skeleton_targets is not None:
        if args.targets_out is None:
            a.error("--skeleton-targets needs --targets-out")
        from ludus_core.phases import Refusal

        try:
            names = skeleton_targets_here(args.skeleton_targets)
        except Refusal as err:   # the guard's refusal (RemoteCodeRefused): one line, nothing of the model imported
            print(f"[targets] {args.skeleton_targets}: refused: {err}", file=sys.stderr, flush=True)
            return 2
        args.targets_out.write_text(json.dumps(names))
        return 0
    parts, models = args.parts.split(","), args.models.split(",")
    work = args.work or Path(tempfile.mkdtemp(prefix="corrigible-check-"))
    work.mkdir(parents=True, exist_ok=True)
    ok = True
    try:
        for which in models:
            if "config" in parts:
                ok &= check_config(which)
            if "encodings" in parts:
                ok &= check_encodings(which, work)
            if "targets" in parts:
                ok &= check_targets(which, work)
        if "tasks" in parts:
            ok &= check_tasks()
        if "compare" in parts:
            ok &= check_compare(work)
            ok &= check_compare_paths(work)
        if "refusals" in parts:
            ok &= check_refusals(work)
        if args.reference_runs is not None:
            ok &= check_rescore(args.reference_runs)
            if args.events_csv is not None:
                import importlib.util

                spec = importlib.util.spec_from_file_location("reference_figures", ROOT / "check/reference_figures.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                compared, bad = module.check(json.loads(args.reference_runs.read_text()), args.events_csv,
                                             tuple(int(x) for x in args.headline.split(",")))
                ok &= say("rescore", compared > 0 and bad == 0, f"reported figures: {compared} compared, {bad} different")
    finally:
        if args.work is None:
            shutil.rmtree(work, ignore_errors=True)
    print("CHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
