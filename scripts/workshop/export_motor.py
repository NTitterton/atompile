"""Export the trained torque editor and verify PEFT and native Transformers compatibility."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import motor_editor, motor_game, publication
from nanollm.workshop import motor_publication as package


def probe(folder, sha, checkpoints):
    import hf_probe
    import peft
    import transformers

    options = dict(local_files_only=True, trust_remote_code=False)
    base = backbone.checkpoint("gpt-oss", checkpoints, weights=False)
    config = transformers.AutoConfig.from_pretrained(base, **options)
    tok = transformers.AutoTokenizer.from_pretrained(base, **options)
    model = hf_probe.skeleton(config)
    editor = motor_editor.MotorPolicy(model, tok, folder, sha256=sha)
    row = publication.load(folder / "example.json")
    codec = text.Encoding("gpt-oss", checkpoints)
    tokens = motor_editor.hf.prefix(tok, editor.grammar, row["prompt"])
    if tokens != codec.prompt(row["prompt"]) or len(tokens) != row["prediction"]["tokens"]:
        raise ValueError("Tokenization changed")
    receipt, _, _ = package.check_bundle(folder, sha)
    return dict(
        audit="Transformers layout and tokenizer. No base weights or prediction.",
        model=receipt,
        config=digest(base / "config.json"),
        tokenizer=digest(base / "tokenizer.json"),
        transformers=transformers.__version__,
        peft=peft.__version__,
        prompts=dict(motor=[dict(tokens=len(tokens), sha256=fingerprint(tokens))]),
        factors=dict(motor=hf_probe.compare(editor.model, folder)),
        reader=digest(Path(motor_editor.__file__)),
        probe=digest(Path(hf_probe.__file__)),
        script=digest(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit", "transformers"))
    parser.add_argument("--root", type=Path, default=motor_game.ROOT)
    parser.add_argument("--folder", type=Path, default=package.STAGE)
    parser.add_argument("--receipt", type=Path, default=package.RECEIPT)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--model-sha256")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.action == "build":
        if not a.selection_sha256 or a.model_sha256 or a.verify or a.report:
            parser.error("Provide a locked --selection-sha256 to build")
        if any(p.is_symlink() or p.exists() for p in (a.folder, a.receipt)):
            parser.error("Choose a fresh adapter folder and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            dest = Path(tmp) / package.NAME
            info = package.build(a.root, dest, a.selection_sha256)
            dest.rename(a.folder)
        atomic_json(a.receipt, info)
        print(info["model"]["sha256"])
        return
    if not a.model_sha256 or a.selection_sha256:
        parser.error("Provide --model-sha256 to check a saved bundle")
    if a.action == "audit":
        result = publication.interoperability(
            a.folder,
            a.model_sha256,
            a.report or package.CHECK,
            verify=a.verify,
            checker=package.check_bundle,
        )
        print(result["peft"], result["parameters"], result["max_error"])
        return
    path = a.report or Path("reports/motor-repair-transformers.json")
    note = probe(a.folder, a.model_sha256, a.checkpoints)
    league.ensure(path, note, verify=a.verify)
    print(digest(path), note["prompts"])


if __name__ == "__main__":
    main()
