"""Model adapters. Each adapter declares its topology and stage semantics; unknown models are rejected."""

from tools.ffn_observatory.adapters import stage3_integer, stage3_sequence

ADAPTERS = {
    stage3_sequence.ADAPTER_ID: stage3_sequence,
    stage3_integer.ADAPTER_ID: stage3_integer,
}


def get_adapter(adapter_id: str):
    """Resolve a registered adapter or fail with the supported identifiers."""
    try:
        return ADAPTERS[adapter_id]
    except KeyError as error:
        raise ValueError(f"unsupported adapter {adapter_id!r}; expected one of {sorted(ADAPTERS)}") from error
