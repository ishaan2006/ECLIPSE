"""S3-T10.1 deterministic, bounded E035 matrix reference fixture."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "golden/stage3_kernel/e035_matrix.json"


def test_e035_fixture_is_256_square_ternary_with_32_active_per_row_and_exact_reference():
    data = json.loads(FIXTURE.read_text())
    matrix = data["matrix_ternary"]
    values = data["input_signed_int8"]
    assert data["shape"] == [256, 256]
    assert len(matrix) == 256 and len(values) == 256
    assert all(len(row) == 256 and set(row) <= {-1, 0, 1} for row in matrix)
    assert all(sum(weight != 0 for weight in row) == 32 for row in matrix)
    expected = [sum(weight * value for weight, value in zip(row, values, strict=True)) for row in matrix]
    assert expected == data["expected_int32"]
