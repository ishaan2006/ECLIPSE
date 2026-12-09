"""Read-only HTTP API for saved FFN Observatory runs."""

from tools.ffn_observatory.server.app import create_server

__all__ = ["create_server"]
