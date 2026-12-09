"""Create CHATKEY AppVar for the scripted CEmu mock-chat demonstration."""
from pathlib import Path

from tools.calculator_appvar_io import convert_raw_bytes_to_archived_appvar

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "build/S3-T12"
PAYLOAD = bytes((3, ord("h"), ord("i"), ord("\n")))
convert_raw_bytes_to_archived_appvar(PAYLOAD, "CHATKEY", OUTPUT)
print(OUTPUT / "CHATKEY.8xv")
