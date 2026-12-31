"""The tools behind ruby inspect, configure, doctor, client, bench, catalog, top, transcript and profile.

Each module has add(subparsers, common) and run(args, rb); rb is the ruby.py module (cards, manifest, registry, commands).
Standard library only. Files, server replies and profiles are untrusted input: bounded, checked, and never run."""
import importlib

COMMANDS = {"inspect": "inspector", "configure": "configure", "doctor": "doctor", "client": "clients", "bench": "bench", "catalog": "catalog",
            "top": "top", "transcript": "transcript", "profile": "tuning", "plan": "plan224",
            "library": "library", "compare": "profiles", "update": "update"}


def add_commands(sub, common):
    for mod in COMMANDS.values():
        importlib.import_module("." + mod, __name__).add(sub, common)


def run(args, rb):
    """run a command; None when it is not one of these."""
    import sys

    from .common import KitError
    from .gguf import GGUFError
    if args.cmd not in COMMANDS:
        return None
    try:
        return importlib.import_module("." + COMMANDS[args.cmd], __name__).run(args, rb)
    except (KitError, GGUFError) as e:
        print("ruby %s: %s" % (args.cmd, e), file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 0
    except OSError as e:
        print("ruby %s: %s: %s" % (args.cmd, e.filename or "", e.strerror or e), file=sys.stderr)
        return 1
