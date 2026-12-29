# Experiments contract vectors

Copied, unchanged, from `docs/specs/experiments/vectors/` in
[ModaLabs/ModaObservability](https://github.com/ModaLabs/ModaObservability).
They are the shared answers every Moda SDK must give: the Node SDK runs the
same files, and that is what keeps the two SDKs identical.

| File | What it checks |
| --- | --- |
| `hash.json` | MurmurHash3 answers and the string encoding |
| `bucketing.json` | Buckets for salt and unit pairs, unit ID handling, split walks |
| `decisions.json` | Full decisions: every reason code and targeting operator |
| `spellings.json` | Decisions on JSON text: numbers written as `5000.0`, `5e3` or past 2^53 |
| `rules.example.json` | A valid rules document with every kind of option |

`SOURCE` records the commit they were copied from.
`tests/moda_experiments/test_contract_vectors.py` runs them.

## Refreshing

Never edit these files by hand and never regenerate them from this SDK: a
changed expected value is a change to the wire contract, made in
ModaObservability first. To pick up a new contract revision:

```bash
# from the repository root; the ref defaults to main
scripts/refresh-experiment-vectors.sh [git-ref]
cd packages/moda && uv run pytest tests/moda_experiments/test_contract_vectors.py
```

If a vector then fails, port the matching change from
`packages/experiments-contract/python/moda_experiments_contract.py` into
`moda/experiments/_contract.py`.
