"""Fetch the Stage A data into data/. Nothing here is kept in the repository.

    python get_data.py
    python get_data.py big     # also the rest of the Wikipedia sample (fold/, FOLD_STREAM=big)

AO-CHILDES and the Wikipedia sample come from the public BabyBERTa
repository, BLiMP from its authors' repository.
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CORPORA = "https://raw.githubusercontent.com/phueb/BabyBERTa/master/data/corpora/"
BLIMP = "https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/"


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    print("fetching", url, flush=True)
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)


def main():
    os.makedirs(os.path.join(DATA, "blimp"), exist_ok=True)
    more = ("wikipedia2.txt", "wikipedia3.txt") if "big" in sys.argv[1:] else ()
    corpora = ("aochildes.txt", "wikipedia1.txt") + more
    for name in corpora:
        fetch(CORPORA + name, os.path.join(DATA, name))
    names = [l.strip() for l in open(os.path.join(DATA, "blimp_names.txt")) if l.strip()]
    for n in names:
        fetch(BLIMP + n + ".jsonl", os.path.join(DATA, "blimp", n + ".jsonl"))
    print("data ready: %d corpora, %d BLiMP paradigms" % (len(corpora), len(names)))


if __name__ == "__main__":
    sys.exit(main())
