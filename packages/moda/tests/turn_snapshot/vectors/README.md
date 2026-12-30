# Turn snapshot vectors

What the Node SDK (`moda-ai/turn-snapshot`) produces for the same inputs. They
are what keeps the two SDKs' hashes and snapshots identical.

| File | What it checks |
| --- | --- |
| `canonical.json` | Canonical JSON text and its sha256: key order, numbers, unicode, escapes |
| `tool-hashes.json` | `schemaHash` of a tool's description and input schema |
| `snapshots.json` | Whole snapshots and the files they upload, including the size limits |

Never edit them by hand or write them from Python. `SOURCE` is the Node commit
they came from. To refresh them, with `bun install` done in the Node checkout:

```bash
bun packages/moda/tests/turn_snapshot/vectors/generate.ts <moda-node checkout>
```
