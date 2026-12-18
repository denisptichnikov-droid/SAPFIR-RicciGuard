"""Serial version of hybrids.questions for environments without a process pool."""
from hybrids.questions import ALL,SEEDS,HERE,batch,write


def run():
    rows = []
    for panel in ALL:
        for seed in SEEDS:
            rows.extend(batch((panel,seed)))
        print(panel,len(rows),flush=True)
    write(HERE/"runs.csv",rows)


if __name__=="__main__":
    run()
