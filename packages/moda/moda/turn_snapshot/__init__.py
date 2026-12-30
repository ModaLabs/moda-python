"""Turn snapshots: record what an agent's turn started from, so Moda can replay it.

    import moda

    moda.init()
    snapshots = moda.TurnSnapshots("code-review", commit=os.environ["GIT_SHA"])
    snapshots.capture(turn_id, conversation_id=conversation_id, tools=tools, state={"plan": "trial"})
    moda.flush()
"""

from moda.turn_snapshot._canonical import canonical_json, sha256_hex, tool_schema_hash
from moda.turn_snapshot._snapshots import MAX_SNAPSHOT_BYTES, SCHEMA, TurnSnapshots, flush

__all__ = [
    "MAX_SNAPSHOT_BYTES",
    "SCHEMA",
    "TurnSnapshots",
    "canonical_json",
    "flush",
    "sha256_hex",
    "tool_schema_hash",
]
