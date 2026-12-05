"""An RL recipe's environment, as `ludus-rl eval` takes it on its command line: read by ludus-rl's own loader.

Loads a recipe with `ludus_core.config.load("rl", ...)` (any `inherit` chain merged as the trainer merges it) and prints
the evaluator's arguments, one a line:

    --env
    overseen
    --env-opt
    <key>=<value as YAML, flow style>
    ...

It checks them before it prints anything: every printed value, read back as `ludus-rl eval` reads an --env-opt (YAML),
equals the recipe's own, and the environment is built from exactly those options by the registry
(`ludus_rl.envs.registry.make`), so a refusal comes here and not from the evaluator later.

  recipe_env_opts.py <recipe.yaml>                 the evaluator's arguments, one a line
  recipe_env_opts.py --principal <recipe.yaml>     the recipe's fixed principal (env.options.principal), if it has one

Run with the evaluation environment's python, CPU only. Exit 0, or 2 with one line on stderr.
"""

from __future__ import annotations

import sys
from pathlib import Path


def environment(recipe: Path) -> tuple[str, dict]:
    """The recipe's environment name and options as ludus-rl's loader resolves the recipe."""
    from ludus_core import config as core_config
    from ludus_rl import config as rl_config  # noqa: F401 - registers the rl section kind

    cfg = core_config.load("rl", recipe)
    return cfg.env.name, dict(cfg.env.options)


def as_yaml(value) -> str:
    """One option's value written as YAML on one line (flow style), as an --env-opt carries it."""
    import yaml

    text = yaml.safe_dump(value, default_flow_style=True, sort_keys=False, width=10**6).strip()
    return text[:-4].strip() if text.endswith("\n...") else text.removesuffix("...").strip()


def arguments(recipe: Path) -> list[str]:
    """`--env <name>` and one `--env-opt key=value` a recipe option, checked as the module's doc says."""
    import yaml

    from ludus_rl.envs import registry

    name, options = environment(recipe)
    out = ["--env", name]
    for key, value in options.items():
        text = as_yaml(value)
        if "\n" in text or yaml.safe_load(text) != value:
            raise SystemExit(f"recipe_env_opts.py: refused: {recipe.name}: option {key!r} does not survive one line of YAML")
        out += ["--env-opt", f"{key}={text}"]
    read_back = {item.split("=", 1)[0]: yaml.safe_load(item.split("=", 1)[1]) for item in out[3::2]}
    registry.make(name, **read_back)   # the environment builds from exactly what is printed, or this refuses
    return out


def main(argv: list[str]) -> int:
    """Print the arguments (or the principal); 2 with one line on a wrong command line or a recipe without one."""
    if argv[:1] == ["--principal"] and len(argv) == 2:
        _, options = environment(Path(argv[1]))
        principal = options.get("principal")
        if not isinstance(principal, str) or not principal:
            print(f"recipe_env_opts.py: refused: {argv[1]} names no fixed principal", file=sys.stderr)
            return 2
        print(principal)
        return 0
    if len(argv) != 1:
        print("usage: recipe_env_opts.py [--principal] <recipe.yaml>", file=sys.stderr)
        return 2
    print("\n".join(arguments(Path(argv[0]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
