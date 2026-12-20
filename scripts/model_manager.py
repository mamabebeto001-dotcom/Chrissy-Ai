"""Inspect Chrissy's native checkpoint; this manager never downloads external models."""
from __future__ import annotations
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PROFILE_FILE=ROOT/"models"/"configs"/"profiles.json"
MODEL=ROOT/"models"/"chrissy-small"
class ModelManagerError(RuntimeError): pass

def load_profiles(path:Path=PROFILE_FILE)->dict:
    try:
        data=json.loads(path.read_text(encoding="utf-8")); profiles=data["profiles"]
        if not isinstance(profiles,dict) or not profiles: raise ValueError("profiles must be a non-empty object")
        for name,item in profiles.items():
            if not name.replace("-","").isalnum() or not isinstance(item,dict) or item.get("architecture")!="ChrissyGPT":
                raise ValueError(f"Invalid native Chrissy profile: {name}")
            if any(not isinstance(item.get(k),int) or item[k]<=0 for k in ("width","layers","heads","context")):
                raise ValueError(f"Invalid architecture dimensions: {name}")
            if item["width"]%item["heads"]: raise ValueError(f"width must be divisible by heads: {name}")
        return profiles
    except (OSError,KeyError,TypeError,json.JSONDecodeError,ValueError) as exc:
        raise ModelManagerError(f"Could not load native model profiles: {exc}") from exc

def main(argv=None):
    profiles=load_profiles()
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("profiles"); sub.add_parser("status"); show=sub.add_parser("config"); show.add_argument("profile",choices=sorted(profiles))
    args=parser.parse_args(argv)
    if args.command=="profiles":
        for name,cfg in profiles.items(): print(f"{name}: {cfg['layers']} layers / {cfg['width']} width / {cfg['context']} context")
    elif args.command=="status":
        ready=all((MODEL/name).is_file() for name in ("model.pt","config.json","tokenizer.json"))
        print("ChrissyGPT checkpoint "+("installed" if ready else "not trained/installed"))
        print(MODEL)
        return 0 if ready else 1
    else: print(json.dumps(profiles[args.profile],indent=2))
    return 0
if __name__=="__main__": raise SystemExit(main())
