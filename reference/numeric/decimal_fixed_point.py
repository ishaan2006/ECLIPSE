"""T048: Decimal fixed-point quantities vs binary fixed-point vs OS BCD arithmetic (I064).

Compares:
1. Arm 1: Decimal fixed point (mantissa * 10^exponent) with half-up and half-even rounding.
2. Arm 2: Binary fixed point (Q16.16) with binary representation error on decimal tenths.
3. Arm 3: OS arithmetic emulation (TI-OS 9-byte BCD floating point).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DecimalFixed:
    mantissa: int
    exponent: int  # power of 10

    def to_float(self) -> float:
        return self.mantissa * (10.0 ** self.exponent)

    @classmethod
    def from_string(cls, s: str) -> DecimalFixed:
        s = s.strip()
        if "." in s:
            int_part, frac_part = s.split(".", 1)
            -1 if s.startswith("-") else 1
            exp = -len(frac_part)
            raw = int(int_part + frac_part)
            return cls(raw, exp)
        return cls(int(s), 0)

    def round_to_scale(self, target_exp: int, mode: str = "half_even") -> DecimalFixed:
        """Round decimal to target exponent (e.g. -2 for cents)."""
        if self.exponent >= target_exp:
            diff = self.exponent - target_exp
            return DecimalFixed(self.mantissa * (10 ** diff), target_exp)
        
        diff = target_exp - self.exponent
        divisor = 10 ** diff
        q, r = divmod(abs(self.mantissa), divisor)
        sign = -1 if self.mantissa < 0 else 1

        if mode == "half_up":
            if r * 2 >= divisor:
                q += 1
        elif mode == "half_even":
            half = divisor // 2
            if r > half or (r == half and q % 2 == 1):
                q += 1
        return DecimalFixed(sign * q, target_exp)

    def add(self, other: DecimalFixed) -> DecimalFixed:
        if self.exponent == other.exponent:
            return DecimalFixed(self.mantissa + other.mantissa, self.exponent)
        if self.exponent < other.exponent:
            diff = other.exponent - self.exponent
            return DecimalFixed(self.mantissa + other.mantissa * (10 ** diff), self.exponent)
        diff = self.exponent - other.exponent
        return DecimalFixed(self.mantissa * (10 ** diff) + other.mantissa, other.exponent)

    def sub(self, other: DecimalFixed) -> DecimalFixed:
        neg_other = DecimalFixed(-other.mantissa, other.exponent)
        return self.add(neg_other)

    def mul(self, other: DecimalFixed) -> DecimalFixed:
        return DecimalFixed(self.mantissa * other.mantissa, self.exponent + other.exponent)


@dataclass(frozen=True)
class BinaryFixedQ16:
    """Q16.16 binary fixed point: 32-bit signed with 16 fractional bits."""
    raw: int  # int32

    SCALE: int = 65536  # 2^16

    @classmethod
    def from_float(cls, x: float) -> BinaryFixedQ16:
        return cls(round(x * cls.SCALE))

    def to_float(self) -> float:
        return self.raw / self.SCALE

    def add(self, other: BinaryFixedQ16) -> BinaryFixedQ16:
        return BinaryFixedQ16(self.raw + other.raw)

    def sub(self, other: BinaryFixedQ16) -> BinaryFixedQ16:
        return BinaryFixedQ16(self.raw - other.raw)

    def mul(self, other: BinaryFixedQ16) -> BinaryFixedQ16:
        return BinaryFixedQ16((self.raw * other.raw) >> 16)


@dataclass(frozen=True)
class TIOSRealBCD:
    """Emulation of TI-OS 9-byte BCD floating point.
    
    Format:
    - Byte 0: Flags (bit 7: 0 = positive, 1 = negative)
    - Byte 1: Exponent biased by 0x80 (10^(exp - 0x80))
    - Bytes 2..8: 14 BCD digits (7 bytes, high nibble first)
    """
    is_negative: bool
    exponent: int  # decimal exponent (-128..127)
    digits: tuple[int, ...]  # 14 decimal digits, first digit non-zero unless zero

    @classmethod
    def from_float(cls, x: float) -> TIOSRealBCD:
        if x == 0.0:
            return cls(False, 0, (0,) * 14)
        is_neg = x < 0.0
        val = abs(x)
        exp = math.floor(math.log10(val))
        norm = val / (10.0 ** exp)
        digits = []
        rem = norm
        for _ in range(14):
            d = math.floor(rem)
            d = min(9, max(0, d))
            digits.append(d)
            rem = (rem - d) * 10.0
        return cls(is_neg, exp, tuple(digits))

    def to_float(self) -> float:
        if all(d == 0 for d in self.digits):
            return 0.0
        mant = sum(d * (10.0 ** (-i)) for i, d in enumerate(self.digits))
        val = mant * (10.0 ** self.exponent)
        return -val if self.is_negative else val

    def pack_bytes(self) -> bytes:
        b0 = 0x80 if self.is_negative else 0x00
        b1 = (self.exponent + 0x80) & 0xFF
        b_digits = bytearray(7)
        for i in range(7):
            d_high = self.digits[2 * i] & 0x0F
            d_low = self.digits[2 * i + 1] & 0x0F
            b_digits[i] = (d_high << 4) | d_low
        return bytes([b0, b1]) + bytes(b_digits)
