"""Compare the last three durable Small checkpoints directly on one independent matched arena."""
from learning_watch import RAW,arena


def run():
    records={}
    for million,upd in ((6,736),(8,992),(10,1221)):
        cp,=RAW.glob(f"swb-research-*/results/scale-learn/update-{upd:07d}.pt")
        records[million]=cp
    for newer,older in ((10,8),(8,6),(10,6)):
        arena(f"late-small-{newer}m-vs-{older}m",records[newer],records[older],8,27891971,"v61-runtime")


if __name__=="__main__":run()
