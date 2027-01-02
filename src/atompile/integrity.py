"""Verify a dataset, adapter or complete release without model or Hub dependencies."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .fetch import digest

FORMAT = "nanollm-snapshots-v1"
EXPERIMENTS = "nanollm-experiments-v1"
SUPPLEMENTS = (
    "robust",
    "robust-cycles",
    "contact-training",
    "moving-contacts",
    "matched",
    "cycle-inputs",
    "cycle-play",
    "screens",
    "governor",
    "joint-design",
    "cold-starts",
    "edited-fields",
    "bevel",
    "bevel-flex",
    "bevel-control",
    "preserve-repairs",
    "event-prompts",
    "support-repairs",
    "bridge-search",
    "carbon-lineages",
    "balanced-cuts",
    "gear-inspections",
    "shaft-trials",
    "light-machines",
    "torque-levels",
    "split-gears",
    "brake-tolerance",
    "event-results",
    "split-tolerance",
    "contact-checks",
    "five-brakes",
    "second-gears",
    "fine-brakes",
    "gap-repairs",
    "cut-permutations",
    "triple-starts",
    "tooth-subsets",
    "rim-replays",
    "held-shapes",
    "shaft-windows",
    "released-shapes",
    "startup-readings",
    "prepared-contacts",
    "repair-paths",
    "peak-contacts",
    "neighbor-repairs",
    "start-repairs",
    "trim-repairs",
    "atombench",
    "open-exchange",
    "gear-service",
    "repair-cycles",
    "repeated-loads",
    "gear-recovery",
    "exchange-loads",
    "load-feedback",
    "tooth-launches",
    "trimmed-gears",
    "balanced-gears",
    "rim-signals",
    "tooth-directions",
    "machine-practice",
    "gear-rims",
    "loaded-mesh",
    "rim-limits",
    "rim-angles",
    "rim-histories",
    "pair-trial",
    "fixed-rim",
    "one-tooth",
    "tooth-combinations",
    "rim-responses",
    "whole-pattern",
    "edit-ranking",
    "elastic-gears",
    "sectors",
    "gear-bodies",
    "rebuild",
    "mounting-repeats",
    "shims",
    "two-drives",
    "motor-league",
    "bevel-open-loop",
    "designer-control",
    "repair-episodes",
    "fixed-torque",
    "gear-balance",
    "mounting-changes",
    "bevel-pitch",
    "fixed-gears",
    "static-load",
    "bevel-restart",
    "edit-credit",
    "rivals",
    "repairs",
    "bevel-forces",
    "bevel-launch",
    "full-turns",
)
FULL_HEAD = "full-turns-output-v1"
JOINT_HEAD = "joint-design-head-v1"
RIVAL_POLICIES = "rivals-policies-v1"
REPAIR = "gpt-oss-repair-v1"
CREDIT = "gpt-oss-repair-credit-v1"
RESET = "gpt-oss-repair-reset-v1"
MOTOR_EDIT = "gpt-oss-motor-repair-v1"
DRIVE_SELECTOR = "gpt-oss-drive-selector-v1"
SHIM_PLAYERS = "gpt-oss-shim-players-v1"
REBUILD_PLAYERS = "gpt-oss-rebuild-players-v1"
SECTOR_PLAYERS = "gpt-oss-sector-players-v1"
RANKING_PLAYERS = "gpt-oss-ranking-players-v1"
EXCHANGE_PLAYERS = "gpt-oss-exchange-players-v1"
PATTERN_PLAYERS = "gpt-oss-pattern-players-v1"
COMBINATION_PLAYERS = "gpt-oss-combination-players-v1"
TOOTH_REPAIRERS = "gpt-oss-tooth-repairers-v1"
PAIR_DESIGNERS = "gpt-oss-pair-designers-v1"
FEEDBACK_DESIGNERS = "gpt-oss-feedback-designers-v1"
START_PLAYERS = "gpt-oss-start-players-v1"
NEIGHBOR_PLAYERS = "gpt-oss-neighbor-players-v1"
CENTERED_PLAYERS = "gpt-oss-centered-players-v1"
PRESERVE_PLAYERS = "gpt-oss-preserve-players-v1"
INSPECTION_PLAYERS = "gpt-oss-inspection-players-v1"
CONTEXT_PLAYERS = "gpt-oss-context-players-v1"
SHUFFLED_PLAYERS = "gpt-oss-shuffled-players-v1"
SEPARATE_PLAYERS = "gpt-oss-separate-players-v1"
REWARD_PLAYERS = "gpt-oss-reward-players-v1"
BRAKE_PLAYERS = "gpt-oss-brake-players-v1"
BRIDGE_PLAYERS = "gpt-oss-bridge-players-v1"
SUPPORT_PLAYERS = "gpt-oss-support-players-v1"
SIGN_PLAYERS = "gpt-oss-sign-players-v1"
CHAIN_PLAYERS = "gpt-oss-chain-players-v1"
BOUNDED_PLAYERS = "gpt-oss-bounded-players-v1"
REPLY_DESIGNERS = "gpt-oss-reply-designers-v1"
# A local bundle must have a known layout before it can enter the public index.
MODEL_LAYOUTS = {
    SHIM_PLAYERS: {
        "README.md",
        "settings.json",
        "hardware.json",
        "architecture.json",
        "example.json",
        "measurements.json",
        "training.json",
        "choices.json",
        "results.json",
        "logits/base.safetensors",
        "logits/scores.safetensors",
        "logits/alternate.safetensors",
        *(
            f"logits/{seed}-{name}.safetensors"
            for seed in (2731503, 2731504, 2731505)
            for name in ("trace", "scores")
        ),
        *(
            prefix + path
            for prefix in (
                "",
                "supervised/",
                "direct/",
                "tester/",
                *(
                    f"{seed}/{policy}/"
                    for seed in (2731504, 2731505)
                    for policy in ("supervised", "direct", "league", "tester")
                ),
            )
            for path in ("adapter_config.json", "adapter_model.safetensors")
        ),
    },
    DRIVE_SELECTOR: {
        "README.md",
        "settings.json",
        "hardware.json",
        "architecture.json",
        "example.json",
        "training.json",
        "choices.json",
        "results.json",
        "training-trace.json",
        "fit-scores.json",
        *(
            prefix + path
            for prefix in ("", "supervised/", "direct/")
            for path in ("adapter_config.json", "adapter_model.safetensors")
        ),
    },
    MOTOR_EDIT: {
        "README.md",
        "settings.json",
        "motor.json",
        "architecture.json",
        "example.json",
        "selection.json",
        "results.json",
        "league.json",
        "adapter_config.json",
        "adapter_model.safetensors",
        "compact/motor.safetensors",
    },
    RESET: {
        "README.md",
        "settings.json",
        "reset.json",
        "architecture.json",
        "example.json",
        "selection.json",
        "results.json",
        "league.json",
        "adapter_config.json",
        "adapter_model.safetensors",
        "compact/reset.safetensors",
    },
    CREDIT: {
        "README.md",
        "settings.json",
        "credit.json",
        "selection.json",
        "results.json",
        "architecture.json",
        "example.json",
        *(f"training/{k}.json" for k in ("gain", "random", "preference")),
        *(f"compact/{k}.safetensors" for k in ("gain", "random", "preference")),
        *(
            prefix + path
            for prefix in ("", "random/", "preference/")
            for path in ("adapter_config.json", "adapter_model.safetensors")
        ),
    },
    REPAIR: {
        "README.md",
        "settings.json",
        "architecture.json",
        "example.json",
        "selection.json",
        "results.json",
        "supervised.json",
        "league.json",
        "adapter_config.json",
        "adapter_model.safetensors",
        "imitation/adapter_config.json",
        "imitation/adapter_model.safetensors",
        "compact/sft.safetensors",
        "compact/league.safetensors",
    },
    RIVAL_POLICIES: {
        "README.md",
        "settings.json",
        "architecture.json",
        "policies.safetensors",
        "selection.json",
        "results.json",
    },
}
# An explicit manifest can be verified before the release enters the public index.
MODEL_LAYOUTS[REBUILD_PLAYERS] = (
    MODEL_LAYOUTS[SHIM_PLAYERS] - {"logits/scores.safetensors", "logits/alternate.safetensors"}
) | {
    "shims.json",
    "opening.json",
    "screen.json",
    "final.json",
    "drafts.json",
    "logits/observed.safetensors",
    "logits/swapped.safetensors",
}
MODEL_LAYOUTS[SECTOR_PLAYERS] = (
    MODEL_LAYOUTS[SHIM_PLAYERS] - {"logits/scores.safetensors", "logits/alternate.safetensors"}
) | {
    "shims.json",
    "menus.json",
    "observations.json",
    "evaluation.json",
    "logits/ordered.safetensors",
    "logits/relabelled.safetensors",
}
MODEL_LAYOUTS[EXCHANGE_PLAYERS] = (
    MODEL_LAYOUTS[SHIM_PLAYERS] - {"logits/scores.safetensors", "logits/alternate.safetensors"}
) | {
    "shims.json",
    "queries.json",
    "inputs.json",
    "evaluation.json",
    "logits/original.safetensors",
    "logits/reverse.safetensors",
}
MODEL_LAYOUTS[PATTERN_PLAYERS] = (
    MODEL_LAYOUTS[SHIM_PLAYERS] - {"logits/alternate.safetensors"}
) | {
    "shims.json",
    "teacher.json",
    "inputs.json",
    "evaluation.json",
}
MODEL_LAYOUTS[COMBINATION_PLAYERS] = {
    "README.md",
    "settings.json",
    "hardware.json",
    "shims.json",
    "game.json",
    "measurements.json",
    "teacher.json",
    "inputs.json",
    "feedback.json",
    "markers.json",
    "evaluation.json",
    "observations.json",
    "results.json",
    *(
        prefix + file
        for prefix in ("", "ranked/")
        for file in MODEL_LAYOUTS[SHIM_PLAYERS]
        if file
        not in {"README.md", "settings.json", "hardware.json", "measurements.json", "results.json"}
    ),
}
MODEL_LAYOUTS[TOOTH_REPAIRERS] = {
    name.replace("ranked/", "plain/") for name in MODEL_LAYOUTS[COMBINATION_PLAYERS]
} | {"labels.json", "controls.json"}
MODEL_LAYOUTS[PAIR_DESIGNERS] = {
    name for name in MODEL_LAYOUTS[TOOTH_REPAIRERS] if not name.startswith("plain/")
}
MODEL_LAYOUTS[FEEDBACK_DESIGNERS] = MODEL_LAYOUTS[PAIR_DESIGNERS] | {
    "pair.json",
    "placements.json",
    "grid.json",
    "baseline.json",
}
MODEL_LAYOUTS[START_PLAYERS] = (MODEL_LAYOUTS[PATTERN_PLAYERS] - {"teacher.json"}) | {
    "tokens.json",
    "questions.json",
}
MODEL_LAYOUTS[NEIGHBOR_PLAYERS] = (MODEL_LAYOUTS[START_PLAYERS] - {"logits/scores.safetensors"}) | {
    "prior.json",
    "previous.json",
    "logits/observed.safetensors",
    "logits/swapped.safetensors",
}
MODEL_LAYOUTS[CENTERED_PLAYERS] = (MODEL_LAYOUTS[START_PLAYERS] - {"logits/scores.safetensors"}) | {
    "prior.json",
    "previous.json",
    "reference.json",
    "choices-2.json",
    "choices-3.json",
    "after-1.json",
    "after-2.json",
    "logits/first.safetensors",
    "logits/second.safetensors",
    "logits/third.safetensors",
}
MODEL_LAYOUTS[PRESERVE_PLAYERS] = (MODEL_LAYOUTS[START_PLAYERS] - {"logits/scores.safetensors"}) | {
    "prior.json",
    "previous.json",
    "reference.json",
    "learning.json",
    "transitions.json",
    "fixed-settings.json",
    "fixed-training.json",
    "fixed-choices.json",
    "fixed-results.json",
    "explicit-settings.json",
    "explicit-choices.json",
    "explicit-results.json",
    *(
        f"logits/{case}-{i}.safetensors"
        for case in ("observed", "shifted", "explicit", "fixed")
        for i in range(4)
    ),
    *(f"logits/{seed}-fixed.safetensors" for seed in (2731503, 2731504, 2731505)),
    *(
        f"fixed/{seed}/{name}"
        for seed in (2731503, 2731504, 2731505)
        for name in ("adapter_config.json", "adapter_model.safetensors")
    ),
}
MODEL_LAYOUTS[CONTEXT_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-five-brake-design.json",
    "rules-brake-players.json",
    "rules-outer-pairs.json",
    "Diamond_Machine_Parts.LICENSE",
    "brake-drawings.json",
    "reward-questions.json",
    "outer-inputs.json",
    "outer-training.json",
    "outer-choices.json",
    "example.json",
    *(f"logits/test-{view}-{j}.safetensors" for view in ("masked", "visible") for j in range(2)),
    *(
        f"{role}/{stage}/{seed}/{view}/{name}"
        for stage in ("supervised", "fixed", "league")
        for role in ("designer", "inspector")
        for seed in (27010171, 27010172, 27010173)
        for view in ("masked", "visible")
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[SHUFFLED_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-five-brake-design.json",
    "rules-brake-players.json",
    "rules-shuffled-cuts.json",
    "Diamond_Machine_Parts.LICENSE",
    "brake-drawings.json",
    "brake-fit.json",
    "shuffled-cuts.json",
    "shuffled-inputs.json",
    "shuffled-fit.json",
    "shuffled-choices.json",
    "example.json",
    *(f"logits/test-{j}.safetensors" for j in range(6)),
    *(
        f"{role}/{stage}/{seed}/{arm}/{name}"
        for stage in ("supervised", "fixed", "league")
        for role in ("designer", "inspector")
        for seed in (27010171, 27010172, 27010173)
        for arm in ("original", "mixed")
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[SEPARATE_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-five-brake-design.json",
    "rules-brake-players.json",
    "rules-shuffled-cuts.json",
    "Diamond_Machine_Parts.LICENSE",
    "brake-drawings.json",
    "brake-fit.json",
    "rules-separate-cuts.json",
    "separate-probe.json",
    "separate-fit.json",
    "separate-tokens.json",
    "shuffled-cuts.json",
    "shuffled-inputs.json",
    "shuffled-fit.json",
    "separate-choices.json",
    "example.json",
    *(f"logits/test-{j}.safetensors" for j in range(8)),
    *(
        f"{role}/{stage}/{seed}/{name}"
        for stage in ("supervised", "fixed", "league")
        for role in ("designer", "inspector")
        for seed in (27010171, 27010172, 27010173)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[REWARD_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-five-brake-design.json",
    "rules-brake-players.json",
    "rules-reward-steps.json",
    "Diamond_Machine_Parts.LICENSE",
    "brake-drawings.json",
    "brake-fit.json",
    "reward-questions.json",
    "reward-tokens.json",
    "reward-fit.json",
    "reward-choices.json",
    "example.json",
    "logits/test-0.safetensors",
    "logits/test-1.safetensors",
    *(
        f"{role}/{branch}/{seed}/{name}"
        for branch in (
            "supervised",
            "league",
            "coarse_fixed",
            "coarse_league",
            "fine_fixed",
            "fine_league",
        )
        for role in (
            ("designer",) if branch in ("supervised", "league") else ("designer", "inspector")
        )
        for seed in (27010171, 27010172, 27010173)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[BRAKE_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-five-brake-design.json",
    "rules-brake-players.json",
    "Diamond_Machine_Parts.LICENSE",
    "brake-drawings.json",
    "brake-tasks.json",
    "brake-tokens.json",
    "brake-fit.json",
    "brake-players.json",
    "example.json",
    *(
        f"logits/{split}-{j}.safetensors"
        for split, count in (("train", 5), ("test", 2), ("repeat", 1))
        for j in range(count)
    ),
    *(
        f"{role}/{phase}/{seed}/{name}"
        for role in ("designer", "inspector")
        for phase in ("supervised", "fixed", "league")
        for seed in (27010171, 27010172, 27010173)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[BRIDGE_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-two-bridges.json",
    "rules-bridge-game.json",
    "Diamond_Machine_Parts.LICENSE",
    "bridge-interactions.json",
    "bridge-game.json",
    "bridge-tokens.json",
    "bridge-fit.json",
    "bridge-players.json",
    "example.json",
    *(f"logits/pairs-{j}.safetensors" for j in range(5)),
    *(
        f"{role}/{phase}/{seed}/{name}"
        for role in ("design", "challenge")
        for phase in ("supervised", "fixed", "league")
        for seed in (828031, 828032, 828033)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[SUPPORT_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-paired-supports.json",
    "Diamond_Machine_Parts.LICENSE",
    "support-questions.json",
    "support-training.json",
    "support-tokens.json",
    "support-fit.json",
    "support-choices.json",
    "example.json",
    *(f"logits/test-{j}.safetensors" for j in range(2)),
    *(
        f"{role}/{phase}/{seed}/{name}"
        for role in ("design", "challenge")
        for phase in ("supervised", "fixed", "league")
        for seed in (2731503, 2731504, 2731505)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[INSPECTION_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-one-inspection.json",
    "inspection-training.json",
    "inspection-tokens.json",
    "inspection-fit.json",
    "inspection-drawings.json",
    "inspection-initial.json",
    "inspection-choices.json",
    "questions.json",
    "statistics.json",
    "example.json",
    *(f"logits/{case}-{j}.safetensors" for case in ("observed", "shifted") for j in range(4)),
    *(
        f"{role}/{phase}/{seed}/{name}"
        for role in ("designer", "tester")
        for phase in ("supervised", "fixed", "league")
        for seed in (2731503, 2731504, 2731505)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[SIGN_PLAYERS] = {
    "README.md",
    "architecture.json",
    "rules-eight-signs.json",
    "sign-examples.json",
    "sign-tokens.json",
    "sign-fit.json",
    "sign-predictions.json",
    "example.json",
    *(f"logits/test-{j}.safetensors" for j in range(2)),
    *(
        f"{role}/{phase}/{seed}/{name}"
        for role in ("forecast", "inspector")
        for phase in ("supervised", "fixed", "league")
        for seed in (2731506, 2731507, 2731508)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    ),
}
MODEL_LAYOUTS[CHAIN_PLAYERS] = {
    "README.md",
    "settings.json",
    "hardware.json",
    "shims.json",
    "exchange.json",
    "inputs.json",
    "measurements.json",
    "training.json",
    "queries.json",
    "choices.json",
    "evaluation.json",
    "reference.json",
    "orders.json",
    "baseline.json",
    "results.json",
    "architecture.json",
    "codes.json",
    "example.json",
    *(f"logits/{key}.safetensors" for key in ("base", "shared", "unshared")),
    *(
        f"logits/{branch}-{seed}-{kind}.safetensors"
        for branch in ("guided", "isolated")
        for seed in (2731503, 2731504, 2731505)
        for kind in ("trace", "scores")
    ),
    *(
        ("" if (branch, arm, seed) == ("guided", "league", 2731503) else f"{branch}/{arm}-{seed}/")
        + file
        for branch in ("guided", "isolated")
        for seed in (2731503, 2731504, 2731505)
        for arm in ("supervised", "direct", "league", "tester")
        for file in ("adapter_config.json", "adapter_model.safetensors")
    ),
}
MODEL_LAYOUTS[BOUNDED_PLAYERS] = {
    name.replace("guided", "bounded")
    for name in MODEL_LAYOUTS[CHAIN_PLAYERS]
    if "isolated" not in name and name not in {"orders.json", "baseline.json", "reference.json"}
} | {"parent.json", "dictionary.json", "menus.json", "comparison.json"}
MODEL_LAYOUTS[REPLY_DESIGNERS] = {
    "README.md",
    "architecture.json",
    "settings.json",
    "training.json",
    "choices.json",
    "baseline.json",
    "comparison.json",
    "results.json",
    "example.json",
    "measurements.json",
    "hardware.json",
    "pair.json",
    "feedback.json",
    "origins.json",
    "controls.json",
    "plain-training.json",
    "informed-training.json",
    "markers.json",
    "evaluation.json",
    "observations.json",
    "placements.json",
    "inputs.json",
    *(f"logits/{mode}.safetensors" for mode in ("plain", "informed")),
    *(
        f"logits/{mode}-{seed}-{kind}.safetensors"
        for mode in ("plain", "informed")
        for seed in (2731503, 2731504, 2731505)
        for kind in ("scores", "trace")
    ),
    *(
        ("" if (mode, role, seed) == ("informed", "reply", 2731503) else f"{mode}/{role}-{seed}/")
        + file
        for mode in ("plain", "informed")
        for seed in (2731503, 2731504, 2731505)
        for role in ("reply", "floor")
        for file in ("adapter_config.json", "adapter_model.safetensors")
    ),
}
MODEL_LAYOUTS[RANKING_PLAYERS] = {
    "README.md",
    "settings.json",
    "shims.json",
    "hardware.json",
    "menus.json",
    "measurements.json",
    "training.json",
    "choices.json",
    "results.json",
    "observations.json",
    "evaluation.json",
    "architecture.json",
    "example.json",
    *(f"logits/{view}.safetensors" for view in ("original", "plain", "ranked")),
    *(
        view + file
        for view in ("", "ranked/")
        for file in MODEL_LAYOUTS[SHIM_PLAYERS]
        if (
            file.startswith("logits/")
            and file not in {"logits/scores.safetensors", "logits/alternate.safetensors"}
        )
        or file.endswith(("adapter_config.json", "adapter_model.safetensors"))
    ),
}
HEADS = {
    "joint-head": JOINT_HEAD,
    "motor-repair": MOTOR_EDIT,
    "drive-selector": DRIVE_SELECTOR,
    "preserve-players": PRESERVE_PLAYERS,
    "support-players": SUPPORT_PLAYERS,
    "bridge-players": BRIDGE_PLAYERS,
    "sign-players": SIGN_PLAYERS,
    "inspection-players": INSPECTION_PLAYERS,
    "brake-players": BRAKE_PLAYERS,
    "shuffled-players": SHUFFLED_PLAYERS,
    "separate-players": SEPARATE_PLAYERS,
    "centered-players": CENTERED_PLAYERS,
    "neighbor-players": NEIGHBOR_PLAYERS,
    "start-players": START_PLAYERS,
    "bounded-players": BOUNDED_PLAYERS,
    "reply-designers": REPLY_DESIGNERS,
    "chain-players": CHAIN_PLAYERS,
    "exchange-players": EXCHANGE_PLAYERS,
    "feedback-designers": FEEDBACK_DESIGNERS,
    "pair-designers": PAIR_DESIGNERS,
    "tooth-repairers": TOOTH_REPAIRERS,
    "combination-players": COMBINATION_PLAYERS,
    "pattern-players": PATTERN_PLAYERS,
    "ranking-players": RANKING_PLAYERS,
    "sector-players": SECTOR_PLAYERS,
    "rebuild-players": REBUILD_PLAYERS,
    "shim-players": SHIM_PLAYERS,
    "repair-reset": RESET,
    "repair-credit": CREDIT,
    "rival-policies": RIVAL_POLICIES,
    "repair": REPAIR,
    "placement-head": "placement-labels-v1",
    "cycle-head": "drive-teaching-v1",
    "full-head": FULL_HEAD,
}
HEAD_FILES = {
    "README.md",
    "adapter_config.json",
    "adapter_model.safetensors",
    "report.json",
    "example.json",
    "replay.json",
    "selection.json",
    "settings.json",
}
ADAPTERS = ("placement", "force", "assembly", "revision", "library", "motor", "commission")
RECIPE = "provenance/edition.json"
EDITIONS = {
    "machines-v1": "machines",
    "atompile-carbon-v1": "carbon",
    "atompile-preferences-v1": "preferences",
    "atompile-sft-v1": "sft",
}


def head_files(study):
    """Register the exact contents of each kind of policy."""
    if study in MODEL_LAYOUTS:
        return set(MODEL_LAYOUTS[study])
    if study == JOINT_HEAD:
        return {
            "README.md",
            "architecture.json",
            "example.json",
            "settings.json",
            "training.json",
            "replay.json",
            "joint-suggested.safetensors",
            "joint-matched.safetensors",
        }
    if study == FULL_HEAD:
        return HEAD_FILES | {
            f"controls/turn-{group}-heads.safetensors" for group in ("short", "scans", "cycles")
        }
    return set(HEAD_FILES)


def _files(root):
    # Compare to paths discovered on disk before opening anything from a manifest.
    def walk(base):
        for path in base.iterdir():
            if path.is_symlink():
                raise ValueError(f"Expected unpacked files, found link {path}")
            if path.is_dir():
                yield from walk(path)
            elif path.is_file():
                yield path.relative_to(root).as_posix()
            else:
                raise ValueError(f"Expected a regular file at {path}")

    return set(walk(root))


def _index(index):
    data = json.loads(index.read_bytes())
    if not isinstance(data, dict) or data.get("format") not in (FORMAT, EXPERIMENTS):
        raise ValueError("Expected a nanoLLM snapshot index")
    rows = data.get("snapshots")
    if not isinstance(rows, dict) or not all(isinstance(r, dict) for r in rows.values()):
        raise ValueError("Invalid snapshot index")
    return data


def _entry(index, actual):
    rows = _index(index)["snapshots"]
    found = [(k, r) for k, r in rows.items() if r.get("sha256") == actual]
    if len(found) != 1:
        raise ValueError("Manifest has no unique entry in the snapshot index")
    return found[0]


def verify(root: Path, *, sha256=None, index=None):
    """Require an independent manifest pin. Counts include the card and manifest."""
    if (sha256 is None) == (index is None):
        raise ValueError("Supply one trusted manifest SHA-256 or snapshot index")
    manifest = root / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Expected a regular manifest.json")
    raw = manifest.read_bytes()
    signature = hashlib.sha256(raw).hexdigest()
    if index is not None:
        name, expected = _entry(index, signature)
    elif signature != sha256:
        raise ValueError("Different snapshot manifest SHA-256")

    record = json.loads(raw)
    files = record.get("files") if isinstance(record, dict) else None
    if not isinstance(files, dict) or not files or "manifest.json" in files:
        raise ValueError("Invalid snapshot file table")
    experiment = record.get("experiment")
    adapter = record.get("format") == "nanollm-lora-v1" or experiment is not None
    if experiment is not None:
        if (
            set(record) != {"experiment", "files"}
            or not isinstance(experiment, str)
            or experiment not in (*HEADS.values(), *MODEL_LAYOUTS)
            or set(files) != head_files(experiment)
        ):
            raise ValueError("Unrecognized experimental adapter")
    elif adapter:
        if not {"README.md", "adapter_config.json", "adapter_model.safetensors"} <= files.keys():
            raise ValueError("Incomplete adapter")
    elif "readme_sha256" in record and "README.md" not in files and record.get("counts"):
        files["README.md"] = {"sha256": record["readme_sha256"]}
    else:
        raise ValueError("Unrecognized snapshot")
    different = _files(root) ^ (files.keys() | {"manifest.json"})
    if different:
        raise ValueError(f"Missing or unexpected snapshot files {sorted(different)[:4]}")
    total = len(raw)
    for key, row in files.items():
        path = root / key
        size = path.stat().st_size
        if (
            not isinstance(row, dict)
            or ((adapter or key != "README.md") and row.get("bytes") != size)
            or digest(path) != row.get("sha256")
        ):
            raise ValueError(f"Changed snapshot file {key}")
        total += size

    result = dict(
        kind="adapter" if adapter else "dataset",
        sha256=signature,
        files=len(files) + 1,
        bytes=total,
    )
    if experiment is not None:
        result["experiment"] = experiment
    if not adapter and RECIPE in files:
        recipe = json.loads((root / RECIPE).read_bytes())
        version = recipe.get("version") if isinstance(recipe, dict) else None
        if not isinstance(version, str) or version not in EDITIONS:
            raise ValueError("Unrecognized AtomPile edition")
        result.update(edition=EDITIONS[version], parent=recipe.get("parent"))
        if not isinstance(result["parent"], str) or not re.fullmatch(
            "[0-9a-f]{64}", result["parent"]
        ):
            raise ValueError("Missing parent manifest digest")
    if index is not None:
        if expected != result:
            raise ValueError("Snapshot differs from the index")
        result["name"] = name
    return result


def verify_all(root: Path, *, index: Path):
    """Check a complete v1 distribution or the separate research index."""
    data = _index(index)
    expected = data["snapshots"]
    adapters = ["nanollm" if role == "placement" else f"nanollm-{role}" for role in ADAPTERS]
    research = data["format"] == EXPERIMENTS
    names = [*SUPPLEMENTS, *HEADS] if research else ["atompile", *EDITIONS.values(), *adapters]
    if set(expected) != set(names):
        if research:
            raise ValueError(
                f"Expected exactly {len(SUPPLEMENTS)} research datasets and "
                f"{len(HEADS)} experimental adapters"
            )
        raise ValueError("Expected exactly five datasets and seven adapters in the index")
    # Never interpret paths supplied by an index as local filenames.
    for name in names:
        folder = root / name
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Missing or linked snapshot directory {name}")
    pins = [expected[name].get("sha256") for name in names]
    if any(not isinstance(p, str) or not re.fullmatch("[0-9a-f]{64}", p) for p in pins):
        raise ValueError("Invalid manifest SHA-256 in index")
    if len(set(pins)) != len(names):
        raise ValueError("The index must identify each snapshot uniquely")
    rows = {}
    for name, pin in zip(names, pins, strict=True):
        actual = verify(root / name, sha256=pin)
        if actual != expected[name]:
            raise ValueError(f"{name} differs from the index")
        if research:
            if (
                (name in HEADS) != (actual["kind"] == "adapter")
                or actual.get("experiment") != HEADS.get(name)
                or "edition" in actual
            ):
                raise ValueError(f"Different experiment at {name}")
        elif name in EDITIONS.values():
            if actual.get("edition") != name or actual.get("parent") != pins[0]:
                raise ValueError(f"Different edition or parent for {name}")
        elif name in adapters:
            if actual["kind"] != "adapter" or "experiment" in actual:
                raise ValueError(f"Expected adapter for {name}")
        elif actual["kind"] != "dataset" or "edition" in actual:
            raise ValueError("Expected the parent AtomPile dataset")
        rows[name] = actual
    totals = {k: sum(r[k] for r in rows.values()) for k in ("files", "bytes")}
    if any(data.get(k) != v for k, v in totals.items()):
        raise ValueError("File or byte totals differ from the index")
    return dict(snapshots=rows, **totals)
