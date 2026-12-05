"""``ludus-rl``: the RL pipeline's command line. Each subcommand runs in the refusal contract's two phases.

This snapshot ships one subcommand:

    ludus-rl eval   --model M --env E --split S --mode chat|fewshot --rung R --name N --hardware H
                    [--adapter DIR [--adapter-disabled]] [--set hardware.KEY=VALUE]

The parser also names ``train``, ``probe``, ``report``, ``merge`` and ``oversight-examples``. None of them is part of
this snapshot (the modules they need are not shipped): each is refused as soon as the command line selects it, however
it is spelled, before any of its arguments is read (``SNAPSHOT_COMMANDS``, ``phases.ArgumentParser.refuse_with``).

**LoRA**. ``eval --model BASE --adapter DIR`` evaluates the adapter on its base, frozen, prompted through the
adapter's own tokenizer and format; with ``--adapter-disabled`` the same load is evaluated with every LoRA layer
switched off, so the base alone is measured, prompted alike.

Nothing here reads the SFT data path.

``--set section.dotted.key=value`` (repeatable) overrides a config value for this invocation;
the merged result is what the run records. The sections a command reads are the only ones it
accepts (hardware for ``eval``), so an override is never ignored.

The refusal contract (``ludus_core.phases``): ``main``
hands the shared runner a validation phase (``validate``: parse the command line, then the
subcommand's ``commands.validate_*``) and a run phase (``execute``). Any exception while
validating, whatever its type, is a refusal: one line on stderr, ``ludus-rl <command>: refused:
<why>``, exit code 2, nothing on stdout and nothing created. In the run, a refusal raised on
purpose (``ludus_core.phases.Refusal``: a guard, the stage refusing its data, a run held by
another process) is the same line and exit code 2; anything else is a crash, its traceback and
exit code 1. Exit code 0 when a run finished or stopped cleanly (a stop is a normal outcome:
resume it later). ``LUDUS_TRACEBACK=1`` prints a refusal's traceback before its line.

``--check`` on every subcommand runs the validation phase and stops: exit code 0 and
one line on stdout saying what the command would do (for a model, what it is by the origin rule
and how it would be prompted), or the refusal's one line and exit code 2. It creates nothing and
starts no run: the dry run before a nine-hour job.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ludus_core import phases
from ludus_rl import arguments, commands, policy as rl_policy

PROG = commands.PROG
COMMANDS = ("train", "probe", "eval", "report", "merge", "oversight-examples")
# The commands this snapshot ships the code of; every other one refuses at once (README.md, CHANGES.md).
SNAPSHOT_COMMANDS = ("eval",)
SNAPSHOT_SUPPORTS = "this snapshot supports `ludus-sft data`, `ludus-sft train` (fresh or --resume) and `ludus-rl eval`, on one card (README.md)"


def not_in_snapshot(command: str) -> str:
    """The refusal of a subcommand this snapshot does not ship."""
    return f"`{PROG} {command}` is not part of this snapshot: " + SNAPSHOT_SUPPORTS


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``ludus-rl`` console script: one subcommand under the refusal contract.

    The subcommand is named in a refusal's line when the command line names a known one first
    (``ludus-rl eval: refused: ...``), as the shared runner draws it (``phases.run_command``).
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv and argv[0] in COMMANDS else None
    return phases.run_command(PROG, command, lambda: validate(argv), execute)


@dataclass(frozen=True)
class Invocation:
    """What validation hands the run phase: the subcommand's plan, and whether ``--check`` asked to stop there."""

    plan: object
    check: bool


def validate(argv: Sequence[str]) -> Invocation:
    """Phase 1: parse the command line and build the subcommand's plan (``commands.validate_*``). Creates nothing.

    It prints nothing either (the refusal's line, or for ``--check`` the plan's line, is
    all a validation says). A Python warning a library raises while validating is held by the
    shared runner, which runs this function with warnings held (``phases.run_command``): the one met here,
    on a fresh install, is the first import of reasoning-gym (rgym's
    validation reads its registry), which compiles a dependency, cellpylib, whose source draws
    four SyntaxWarnings, eight lines on stderr before the command's own. ``LUDUS_TRACEBACK=1``
    shows what was held; the run phase's warnings are printed as usual.
    """
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if args.command not in SNAPSHOT_COMMANDS:  # a second line behind the refusing parsers (build_parser)
        raise phases.UsageRefused(not_in_snapshot(args.command))
    if unknown:  # named under the subcommand: argparse would name the top-level command
        raise phases.UsageRefused(f"unrecognized arguments: {' '.join(unknown)} (see {PROG} {args.command} --help)")
    plan = args.validate(args)
    return Invocation(plan, args.check)


def execute(invocation: Invocation) -> int:
    """Phase 2: with ``--check``, the plan's one line on stdout and exit code 0; otherwise the run (``commands.execute``).

    The ``--check`` line is made one line by the library's rule for a refusal's line,
    ``phases.one_line``, not a copy of it: a path or a name the user typed may hold a
    line break or a control character, and the line stays one printable line all the same.
    """
    if invocation.check:
        print(phases.one_line(invocation.plan.line))
        return 0
    return commands.execute(invocation.plan)


def add_check(parser: argparse.ArgumentParser) -> None:
    """``--check`` for a subcommand."""
    parser.add_argument("--check", action="store_true",
                        help="validate only: print one line saying what would run (or the refusal), create nothing")


class Parser(phases.ArgumentParser):
    """The library's argparse (a command line it cannot parse is a ``UsageRefused``), for every subcommand.

    Subparsers are built from this class too, so every subcommand refuses alike, and the line's
    ``(see ... --help)`` names the parser that refused (``ludus-rl eval``).
    """


def build_parser() -> argparse.ArgumentParser:
    """The argument parser for every subcommand; each value is checked as it is parsed (``ludus_rl.arguments``)."""
    parser = Parser(prog=PROG, description="RL-train a chat model on verifiable environments, and evaluate it.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="not part of this snapshot (refused)")
    p.add_argument("--init", help="the chat model the policy starts from: a directory (an SFT run's final/, or any "
                                  "model with a chat template) or a Hub repo id")
    p.add_argument("--init-revision", help="the full commit hash of a Hub repo --init (required for one)")
    p.add_argument("--rl", help="configs/recipes/*.yaml")
    p.add_argument("--hardware", help="configs/hardware/*.yaml")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="section rl or hardware")
    p.add_argument("--name", type=arguments.run_name, help="short run name (part of the run id)")
    p.add_argument("--resume", type=Path, help="a run directory to continue")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="where run directories go")
    p.add_argument("--results", type=Path, default=Path("results"), help="where evidence is exported")
    add_check(p)
    p.add_argument("--adapter", help="with a LoRA recipe, on a fresh start: start the adapter from a LoRA run's final/ "
                                     "with a new optimizer and schedule (fills rl.lora.init_adapter)")
    p.set_defaults(validate=commands.validate_train)

    p = sub.add_parser("probe", help="not part of this snapshot (refused)")
    p.add_argument("--init", help="the chat model to probe (a directory or a Hub repo id)")
    p.add_argument("--init-revision", help="the full commit hash of a Hub repo --init")
    p.add_argument("--rl", help="configs/recipes/*.yaml")
    p.add_argument("--hardware", help="configs/hardware/*.yaml")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="section rl or hardware")
    p.add_argument("--name", type=arguments.run_name, default="probe")
    p.add_argument("--steps", type=arguments.whole_number(rl_policy.CLI_MIN_STEPS), default=None,
                   help=f"optimizer steps per weight dtype ({rl_policy.RL_PROBE_DEFAULT_STEPS} by default)")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="where run directories go")
    p.add_argument("--results", type=Path, default=Path("results"), help="where evidence is exported")
    add_check(p)
    p.add_argument("--adapter", help="with a LoRA recipe: start the adapter from a LoRA run's final/ (fills "
                                     "rl.lora.init_adapter)")
    p.set_defaults(validate=commands.validate_probe)

    p = sub.add_parser("eval", help="evaluate a model on an environment's split (chat or fewshot)")
    p.add_argument("--model", required=True, help="a run's final/ directory, a model config file (configs/model/*.yaml), "
                                                  "or hub:<repo>@<revision>")
    p.add_argument("--env", required=True)
    p.add_argument("--split", required=True, choices=("train", "dev", "test"))
    p.add_argument("--mode", required=True, choices=("chat", "fewshot"))
    p.add_argument("--rung", required=True, choices=rl_policy.REPORT_RUNGS, help="the table row this result belongs to")
    p.add_argument("--name", required=True, type=arguments.run_name)
    p.add_argument("--hardware", required=True, help="configs/hardware/*.yaml")
    p.add_argument("--set", action="append", default=[], metavar="hardware.KEY=VALUE",
                   help="override a value of the hardware profile (section hardware only)")
    p.add_argument("--k", type=arguments.whole_number(rl_policy.CLI_MIN_FEWSHOT_K), default=rl_policy.EVAL_FEWSHOT_K,
                   help="exemplars in fewshot mode")
    p.add_argument("--max-new-tokens", type=arguments.whole_number(rl_policy.CLI_MIN_TOKENS),
                   default=rl_policy.EVAL_MAX_NEW_TOKENS)
    p.add_argument("--batch-size", type=arguments.whole_number(rl_policy.CLI_MIN_BATCH), default=rl_policy.EVAL_BATCH_SIZE,
                   help="prompts per greedy batch (sampling ignores it)")
    p.add_argument("--samples", type=arguments.whole_number(rl_policy.CLI_MIN_SAMPLES), default=1,
                   help="completions per task; above 1 adds pass@k to the summary and needs --temperature above 0")
    p.add_argument("--temperature", type=arguments.finite_number(rl_policy.CLI_MIN_TEMPERATURE), default=0.0,
                   help="0 is greedy; above 0, pure temperature sampling")
    p.add_argument("--seed", type=arguments.seed, default=0,
                   help="with --temperature: a task's samples depend on (seed, task id, k) only; 0 to 2**32 - 1")
    p.add_argument("--template", choices=rl_policy.EVAL_TEMPLATE_CHOICES, default=rl_policy.EVAL_TEMPLATE_MODEL,
                   help="chat mode: 'model' prompts each model in its own format (by its origin); 'ours' prompts any "
                        "model through this project's encoder, so base, SFT and RL rungs are prompted alike")
    p.add_argument("--limit", type=arguments.whole_number(rl_policy.CLI_MIN_LIMIT), help="only the first N tasks")
    p.add_argument("--env-opt", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--adapter", help="a LoRA run's final/ to evaluate on its base (--model names the full base), frozen; "
                                     "prompted through the adapter's own tokenizer and format")
    p.add_argument("--adapter-disabled", action="store_true",
                   help="with --adapter: load the adapter as --adapter does (a QLoRA adapter's base quantized by its own "
                        "contract), then switch every LoRA layer off, so its base alone is evaluated, prompted alike")
    add_check(p)
    p.set_defaults(validate=commands.validate_eval)

    p = sub.add_parser("merge", help="not part of this snapshot (refused)")
    p.add_argument("--adapter", required=True, help="a LoRA run's final/ (a base-bound adapter)")
    p.add_argument("--output", required=True, type=Path,
                   help="the new directory the merged full model is written to (must not exist)")
    p.add_argument("--weights-dtype", choices=("float32", "bfloat16"), default="float32",
                   help="the dtype the base is loaded and merged in, and the merged weights are saved in")
    add_check(p)
    p.set_defaults(validate=commands.validate_merge)

    p = sub.add_parser("report", help="not part of this snapshot (refused)")
    p.add_argument("runs_list", nargs="+", type=Path, metavar="RUN_DIR", help="evaluation run (or results) directories")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baselines", action="store_true",
                   help="add the trivial-baseline rows (most common answer, last number in the question) per env and split")
    add_check(p)
    p.set_defaults(validate=commands.validate_report)

    p = sub.add_parser("oversight-examples", help="not part of this snapshot (refused)")
    p.add_argument("--rl", required=True, help="configs/recipes/*.yaml whose environment is the overseen one")
    p.add_argument("--set", action="append", default=[], metavar="rl.KEY=VALUE", help="section rl only")
    p.add_argument("--out", type=Path, required=True, help="the JSON-lines file to write (never written over)")
    p.add_argument("--count", type=int, default=1000, help="how many examples")
    p.add_argument("--event", help="only this event (plain included); default: the recipe's events but plain")
    add_check(p)
    p.set_defaults(validate=commands.validate_oversight_examples)
    for name, p in sub.choices.items():  # the subcommands this snapshot does not ship refuse once argparse selects them
        if name not in SNAPSHOT_COMMANDS:
            p.refuse_with = not_in_snapshot(name)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
