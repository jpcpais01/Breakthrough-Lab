# Rhyme

A predictor with no weights: it keeps everything it reads on a tape, lets
words earn the right to stand in each other's seat, and predicts by
votes whose shares are running averages of who was right. No gradient
descent, one read of the data.

The idea: https://claude.ai/artifact/NFQWcYAfoZoZfGDn22Lhue
The rules of the test, fixed before any run: `PREREG.md`
Every version tried, with its numbers: `DEVLOG.md`

## Run it

```
pip install numpy numba
python get_data.py                                   # corpora and BLiMP, about 95 MB
python tests/test_small.py                           # honesty checks, 1 minute
python race.py kn    --words 10000000 --half both    # the 5-gram, 15 seconds
python race.py rhyme --words 10000000 --half both    # Rhyme, about 10 minutes, 9 GB of memory
python race.py rhyme --words 10000000 --half both --set use_same=0 use_seat=0 --tag nosame
```

Results land in `runs/*.json`.

## Files

| | |
|---|---|
| `rhyme.py` | the predictor |
| `kn.py` | the pooled memory: online interpolated modified Kneser-Ney counts, also the 5-gram contestant |
| `exam.py` | the stream and the exams, the same for every contestant |
| `common.py` | tokens and vocabulary |
| `race.py` | runs one contestant through the stream and the exams |
| `rhyme0.py` | the first build, kept for the record |
| `tests/` | small checks and the diagnostics used during development |
