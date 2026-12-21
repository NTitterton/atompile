"""Run a placement, inspect each failed or successful attempt, then revise up to four times."""

from __future__ import annotations

from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.replay import Recorded, record
from nanollm.search.design import as_example, save_result
from nanollm.search.env import Episode

from .episode import State
from .questions import VERSION, read


def configure(p):
    p.add_argument("spec", type=Path, help="Drive brief or a beam case with a brief")
    p.add_argument(
        "output", type=Path, help="Unused directory for the trial record and best design"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--recorded", type=Path, help="Directory with one recording per call, CPU only"
    )
    group.add_argument("--adapter", type=Path, help="Selected revision adapter")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--parent", type=Path, help="Placement adapter for the first call")
    start.add_argument("--opening", help="A three-digit code for a known installation")
    p.add_argument("--record-to", type=Path, help="New folder to archive the model responses")
    p.add_argument("--budget", type=int, default=5, choices=range(2, 6))
    p.add_argument(
        "--blind", action="store_true", help="Withhold measurements from the revision policy"
    )
    p.add_argument("--no-xyz", action="store_true")


def request(spec, history, visible):
    return (
        dict(version=VERSION, brief=spec, codes=list(history), visible=visible) if history else spec
    )


def replace_adapter(designer, folder, meta, prior):
    """Reuse the frozen model and remove all parent updates before fitting the new reader."""
    from nanollm.posttrain.inference import read_peft

    parent = prior["choice"]
    if meta["choice"]["source"] != parent["alternatives"][parent["recommended"]]["sha256"] or any(
        meta[k] != prior[k]
        for k in ("model", "revision", "attention", "token_ids", "prompt_template")
    ):
        raise ValueError("Revision and placement adapter do not match")
    decoder = designer.decoder
    for layer in decoder.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, projection.base)
    designer.decoder = read_peft(folder, designer.model, decoder.tokens.cpu(), decoder.spec)


def validate(folder):
    info = read(folder / "designer.json")
    if (
        info["choice"].get("format") != VERSION
        or info["model"] != "gpt-oss"
        or any(
            info["files"][k] != digest(folder / k)
            for k in ("adapter_model.safetensors", "adapter_config.json")
        )
    ):
        raise ValueError("Expected an intact drive revision model")
    return info


def solve(example, propose, *, budget=5, visible=True, opening=None):
    """Return the original placement record and each measurement seen during the episode."""
    if example.task != "drive" or not 2 <= budget <= 5:
        raise ValueError("Use a moving drive and two to five calls")
    game = Episode.from_example(example, budget)
    history = []
    replies = []
    while not game.state.done:
        if not history and opening is not None:
            code = opening
            replies.append(dict(manual=code))
        else:
            state = State(example, tuple(history), visible) if history else None
            prompt = state.text() if state else example.prompt
            legal = state.legal if state else example.actions
            result = propose(tuple(history), prompt, legal)
            code = result["moves"][0]
            replies.append(result)
        game.step(code)
        history.append(code)
    return game.state, replies


def run(args):
    if args.output.exists():
        raise FileExistsError("Choose a fresh output path")
    if args.recorded and (args.parent or args.record_to):
        raise ValueError("Replay does not need a model or new recording")
    data = read(args.spec)
    spec = data.get("brief", data)
    try:
        ex = as_example("drive", spec)
    except TypeError as error:
        raise ValueError("Invalid drive request") from error
    visible = not args.blind
    adapters = {}
    if args.opening is not None and args.opening not in ex.actions:
        raise ValueError("Opening outside the legal grid")
    if args.adapter:
        from nanollm.posttrain.inference import Designer

        if not (args.parent or args.opening):
            raise ValueError("Provide the placement adapter or one manual opening")
        meta = validate(args.adapter)
        designer = Designer.open(args.parent or args.adapter)
        adapters["revision"] = digest(args.adapter / "designer.json")
        if args.parent:
            adapters["parent"] = digest(args.parent / "designer.json")
        if args.record_to:
            args.record_to.mkdir(parents=True, exist_ok=False)
    elif not args.recorded:
        raise ValueError("Need two models, one model and an opening, or a recording")
    receipts = {}

    def propose(history, prompt, legal):
        query = request(spec, history, visible)
        name = f"call-{len(history) + 1}.json"
        if args.recorded:
            path = args.recorded / name
            policy = Recorded.open(path, "drive", query)
            key = "revision" if history else "parent"
            if (
                adapters.setdefault(key, policy.data["adapter_sha256"])
                != policy.data["adapter_sha256"]
            ):
                raise ValueError("Changed policy during revision")
            receipts[name] = digest(path)
        else:
            if args.parent and len(history) == 1:
                replace_adapter(designer, args.adapter, meta, read(args.parent / "designer.json"))
            if args.record_to:
                path = args.record_to / name
                folder = args.adapter if history else args.parent
                policy = record(
                    designer, "drive", query, prompt, [legal], folder / "designer.json", path
                )
                receipts[name] = digest(path)
            else:
                policy = designer
        return policy.predict(prompt, legal, keep=5)

    state, predictions = solve(
        ex, propose, budget=args.budget, visible=visible, opening=args.opening
    )
    # A replay encounters the parent first. Serialize the same order as a live run.
    source = dict(
        version=VERSION, visible=visible, opening=args.opening, revision=adapters["revision"]
    )
    if "parent" in adapters:
        source["parent"] = adapters["parent"]
    source["recordings"] = receipts
    result = save_result(args.output, state, ex, predictions, source, xyz=not args.no_xyz)
    from .episode import trace

    detail = trace(ex, [code for code, _ in state.history])
    if detail["best"] != result["best"] or detail["passing"] != result["all_conditions_pass"]:
        raise ValueError("Mismatch between design and revision simulator")
    atomic_json(args.output / "feedback.json", detail)
    for row in detail["attempts"]:
        print(row["code"], f"utility {row['robust']:.5f}", row["passed"], "of 36 passed")
    print("Selected", result["best"], args.output / "design.json")
