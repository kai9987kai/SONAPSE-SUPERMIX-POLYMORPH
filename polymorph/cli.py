"""Command-line entry points for data, training, evidence and the laboratory."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .polyworld import GEOMETRIES, Spec, World
from .polytext import LANGUAGES, SPLIT_START, sample
from .polyground import paired


def main(argv=None):
    parser = argparse.ArgumentParser(prog="polymorph")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train", help="run the paired CPU pilot")
    run.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    run.add_argument("--out", type=Path, default=Path("runs/pilot"))
    run.add_argument("--resume", action="store_true")
    verify = commands.add_parser("verify", help="verify hashes and replay every recorded outcome")
    verify.add_argument("receipt", type=Path)
    world = commands.add_parser("world", help="print a world and its grounded route pair")
    world.add_argument("--seed", type=int, default=17)
    world.add_argument("--width", type=int, default=12)
    world.add_argument("--height", type=int, default=9)
    world.add_argument("--geometry", choices=GEOMETRIES, default="island")
    world.add_argument("--density", type=float, default=.18)
    world.add_argument("--noise", type=float, default=0)
    world.add_argument("--switch-at", type=int)
    world.add_argument("--language", choices=LANGUAGES, default="en")
    text = commands.add_parser("text", help="print a verified registry example")
    text.add_argument("--split", choices=SPLIT_START, default="train")
    text.add_argument("--index", type=int, default=17)
    text.add_argument("--length", type=int, default=64)
    text.add_argument("--language", choices=LANGUAGES, default="en")
    text.add_argument("--genre", choices=("ledger", "dialogue"), default="ledger")
    serve = commands.add_parser("lab", help="serve the local interactive laboratory")
    serve.add_argument("--port", type=int, default=8768)
    serve.add_argument("--receipt", type=Path, default=Path("evidence/pilot-v1/receipt.json"))
    args = parser.parse_args(argv)
    if args.command == "train":
        from .pilot import campaign
        config = json.loads(args.config.read_text(encoding="utf-8"))
        payload = campaign(config, args.out, resume=args.resume)
        value = payload["comparisons"]
    elif args.command == "verify":
        from .pilot import verify as replay
        value = replay(args.receipt)
    elif args.command == "world":
        env = World(Spec(args.width, args.height, args.geometry, args.density,
                         args.switch_at, args.noise), args.seed)
        value = {"world": env.snapshot(), "pair": paired(env, args.language)}
    elif args.command == "text":
        task = sample(SPLIT_START[args.split]+args.index, args.split, args.language,
                      args.length, args.genre)
        value = asdict(task)
    else:
        from .lab import serve_lab
        serve_lab(args.port, args.receipt)
        return
    print(json.dumps(value, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()

