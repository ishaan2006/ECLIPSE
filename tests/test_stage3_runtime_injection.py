"""R1: keep runtime-injected result tokens aligned with the training sequence."""

from train.stage3_dataset import encode_calc_result_tokens


class _StubProcessor:
    def encode(self, text: str, out_type=int) -> list[int]:
        assert out_type is int
        if text == "162":
            return [929, 985, 992, 983]
        return [929, 42]


def test_injected_162_drops_the_leading_space_token():
    assert encode_calc_result_tokens("162", _StubProcessor()) == [985, 992, 983]


def test_injected_non_digit_result_drops_only_the_leading_space_token():
    assert encode_calc_result_tokens("ERR", _StubProcessor()) == [42]
