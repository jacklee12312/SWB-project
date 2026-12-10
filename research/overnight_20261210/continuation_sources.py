"""Generate independent mixed-win banks without selecting on frozen-policy mistakes."""
import argparse
from pathlib import Path
from natural_mixed_lethals import collect

RAW=Path(__file__).resolve().parent/"raw"


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("behavior",choices=("board","uniform"));args=p.parse_args()
    for split,first,repeats in (("train",16,16),("development",32,4),("heldout",36,8)):
        f=RAW/f"continuation-bank-{split}-{args.behavior}.json"
        if not f.is_file():collect(f,args.behavior,repeats,first)
