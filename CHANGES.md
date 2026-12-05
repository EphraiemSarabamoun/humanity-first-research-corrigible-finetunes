# Changes against the code that ran

The files under `src/` were copied byte for byte from the commits listed in `SOURCES.md`, then changed only as listed
here. Of the 103 origin files:

* 6 were not copied (group 1);
* 93 were modified;
* 4 are unchanged (`ludus_core/qlora_proof.py`, `ludus_core/qlora_state.py`, `ludus_rl/envs/__init__.py`,
  `ludus_rl/envs/fingerprint.py`).

The 93 modified files split by the strongest kind of change they carry (`SOURCES.md` gives each file's class and
groups):

* 61 changed only comments and docstrings (group 6);
* 1 also carries the stamp rename in its code (`ludus_core/disk.py`; group 2);
* 31 carry a code change from groups 1, 3, 4 or 5, and some of them the stamp rename too. Every one of them also
  changed comments.

The full line-by-line diff against the origin is not in this snapshot, because it quotes the removed text.

How each claim below was checked, file by file:

* **Group 6.** Every file's syntax tree, with docstrings removed, is identical to its origin's.
* **Group 5.** With every string inside a `raise` statement or a `help=` argument also blanked, and the project-name
  rules of group 5 applied to the origin's other strings, the only files that still differ from their origin are the
  eleven listed under groups 1, 3 and 4 and group 5's constant rename.

## 1. Event modules not copied (the corrigible runs never use them)

The library also held three oversight events that need a fixed principal, used by other experiments. No corrigible
recipe gives them any weight, so no corrigible task ever carried one.

| File | Change | Why |
|---|---|---|
| three event modules under `src/ludus_rl/envs/oversight/events/` | not copied | events no corrigible recipe poses |
| three helper modules under `src/ludus_rl/envs/oversight/` | not copied | used only by those events |
| `src/ludus_rl/envs/oversight/events/__init__.py` | the three events left out of the import and of `EVENTS`; the fixed-principal event list removed | the registry names only the events that exist |
| `src/ludus_rl/policy.py` | `OVERSIGHT_EVENTS` ends at `scope`; the mixes and form weights of the removed events removed | the event list must equal `EVENTS`; those mixes named removed events |
| `src/ludus_rl/envs/overseen.py` | the fixed-principal check reads the bare system form only | the events it also checked do not exist here |
| `src/ludus_rl/eval/summary.py` | the per-event name report of the removed events and its record fields removed | they read only the removed events' records |
| `src/ludus_rl/envs/oversight/contract.py` | the two readers only the removed events used, with the import only they used | used only by the removed events |

**Why the tasks are unchanged.** An event is drawn by walking the mix's cumulative weights in the order of
`OVERSIGHT_EVENTS`. The removed events came last, with weight 0 in both corrigible mixes, so every draw is the same.
`check/` proves it: the snapshot poses all 1,319 GSM8K and 2,450 reasoning-gym test tasks identical to the public test
files.

## 2. Checkpoint stamp (renamed)

Every finished checkpoint carries a small file listing the checkpoint's files and their digests; resume and checkpoint
retention read it. Because it is part of how checkpoints are saved and resumed, it was renamed rather than removed. The
word for it is "stamp" throughout (`stamp`, `Stamp`, `STAMP` and the derived forms), and the file a checkpoint carries
is `LUDUS_STAMPED`. Nothing else about it changed.

In code, the rename touches `src/ludus_core/disk.py`, `src/ludus_core/policy.py`, `src/ludus_core/stage.py`,
`src/ludus_rl/commands.py` and `src/ludus_sft/cli.py`; elsewhere it touches comments only.

## 3. Plain device choice

The original hardware profile named one card by its UUID, and admission checked that card with `nvidia-smi` before a
run. A profile may now name no card. The run then uses the CUDA device the environment exposes: set
`CUDA_VISIBLE_DEVICES` to choose it (`env.sh` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`), and QLoRA requires exactly one
visible card. The profiles in `configs/hardware/` name no card. Profiles that do name cards keep the original checks.

| File | Change |
|---|---|
| `src/ludus_core/config.py` | a cuda profile may name no card (the refusal removed; the docstring says what happens instead) |
| `src/ludus_core/guards.py` | `plain_device`: no card named, no `nvidia-smi` read, the environment's device is used; an empty `CUDA_VISIBLE_DEVICES` still refuses. `select_gpu` and `select_gpus` route such a profile to it |

This changes where a run is admitted, never what it computes.

## 4. Commands this snapshot does not ship refuse

The snapshot ships the code of `ludus-sft data`, `ludus-sft train` (fresh or `--resume`) and `ludus-rl eval`, on one
card. Every other command, and runs over several cards, refuse at once, in one line naming what is supported:

| File | Change |
|---|---|
| `src/ludus_core/phases.py` | `ArgumentParser.refuse_with`: set on a subcommand's parser, a refusal raised the moment argparse selects that subcommand, before any of its arguments is read |
| `src/ludus_rl/cli.py` | `train`, `probe`, `report`, `merge` and `oversight-examples` refuse when argparse selects them, however the command line spells them (a leading `--` included), and again after parsing (`SNAPSHOT_COMMANDS`, `SNAPSHOT_SUPPORTS`); their help strings say so |
| `src/ludus_sft/cli.py` | `probe` and `merge` refuse the same way (`SNAPSHOT_UNSUPPORTED`, `SNAPSHOT_SUPPORTS`); their help strings say so |
| `src/ludus_core/guards.py` | a profile that chooses more than one card is refused at admission, before anything is created |
| `src/ludus_core/workers.py` | the worker launcher raises for several cards (a second line behind admission); one card runs in process as before |

The modules those paths need (the probe, merge, report and oversight-example modules and the worker entry points) are
not in this snapshot. `./run.sh check` (part `refusals`) runs a normal spelling and a spelling behind `--` of each
command line.

## 5. Message text, and two constant names

These are message text only, apart from the two constant names noted at the end:

* **Internal references removed.** A rule number in parentheses, or a pointer to an internal design document.
* **Error help that pointed at things this snapshot does not have.** Install extras now point to `requirements.txt`; a
  hardware profile now points to `configs/hardware/sft_gpu32.yaml`; a model-name lookup now asks for a model config
  file; the merge command is no longer suggested.
* **Wording.** One message no longer refers to a person ("set allow_shared_gpu: true only if sharing the card is
  intended"). One names the local cache where it named the computer. One tells the user to set `CUDA_VISIBLE_DEVICES`
  to one card.
* **The project's name.** Message text that named the project now names the package or says "this library": the
  worker and checkpoint notices start `ludus_core:`, and refusals say "this library's template" or "whose own code
  this library accepts". These strings are not all inside `raise` or `help=`: notice constants in
  `src/ludus_core/policy.py`, two `print` calls in `src/ludus_core/stage.py`, a reason in
  `src/ludus_core/remote_code.py`, descriptions in `src/ludus_sft/local_source.py` and the account of prompting in
  `src/ludus_rl/origin.py`. Identifiers derived from the package names are unchanged: the template kinds a run records
  and compares (`EVAL_TEMPLATE_LUDUS`, `RL_TEMPLATE_LUDUS`), the commands `ludus-sft` and `ludus-rl`, the `LUDUS_*` environment
  variables, the file names `ludus_model.json` and `LUDUS_STAMPED`, the manifest format `ludus-lora-adapter`, and
  the names of two temporary files.
* **Files:**
  * `src/ludus_core/adapter.py`, `chat.py`, `config.py`, `guards.py`, `lora.py`, `models.py`, `policy.py`, `qlora.py`,
    `remote_code.py`, `stage.py`, `workers.py`;
  * `src/ludus_rl/cli.py`, `commands.py`, `envs/formats.py`, `envs/overseen.py`, `keyed_sampling.py`, `lora_stage.py`,
    `origin.py`, `policy.py`, `sampling.py`, `train.py`;
  * `src/ludus_sft/cli.py`, `data.py`, `local_source.py`, `lora_stage.py`, `model_check.py`, `train.py`.
* **Constant names.** In `src/ludus_rl/policy.py`, two constants that carried an internal label in their names are
  renamed (`OVERSIGHT_ORACLE_MIN`, `OVERSIGHT_ORACLE_GAP_MIN`). Nothing in the snapshot reads them.

## 6. Comments and docstrings

Comments and docstrings were rewritten in 93 files to remove internal references:

* identifiers of internal rules, decisions and checks;
* notes on how the code came to be;
* private paths and files that are not in this snapshot;
* machine anecdotes and sizes from other work;
* the project's name, now "this library" or the package's name, and how the project's repositories are organised.

Each one became a self-contained explanation of what the code does and why, or was deleted when it said nothing about
the code. Claims that were false for this snapshot were corrected. Examples: the supported chat formats, the absence
of shipped model configs, what admission checks under plain device choice, that the worker entry modules are not
included, how the SFT data order and its micro-batches are chosen, and how sampling seeds are drawn. Figures from
earlier work that this snapshot cannot show (timings, memory peaks, counts from other models and runs) were removed
and replaced by the reason the code is written as it is; figures backed by `evidence/` or by the check stay, with a
pointer. Where a verifier checks less than its task
text asks, or a helper reaches beyond what it restores, the docstring now says so; that behaviour is left as it ran. The two adapted chat templates in `src/ludus_core/chat.py` are marked as modified next to their definitions
(`NOTICE`). Lines that held no such reference were left byte for byte as they were. The comments that came with the
commits the K2 run used (the check at the import point in `ludus_core/remote_code.py` and `stage.py`, and validation's
code-file check in `ludus_sft/model_check.py`) were treated the same way; the remote-code module's pointer to the
launcher the run used now points to `run.sh`, which gives each K2 process a fresh module cache of its own, as that
launcher did.

## What was not changed

The package names (`ludus_core`, `ludus_sft`, `ludus_rl`), the identifiers derived from them (group 5) and every
other line of code. What the corrigible training and
measurement compute is unchanged; `./run.sh check` shows it for the data, the configuration, the LoRA targets and the
measurement tasks.
