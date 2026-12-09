"""Generate independent integer oracle vectors for the kernel benchmark."""
import random
import re


def make_fixtures(bundle, layout):
    rng = random.Random(31202)
    lines = []

    def vector(name, kind, values):
        def literal(value):
            if isinstance(value, int):
                return str(value)
            return "{" + ",".join(map(literal, value)) + "}"

        width = f"[{len(values[0])}]" if isinstance(values[0], (list, bytes)) else ""
        lines.append(f"static const {kind} {name}[]{width} = {literal(values)};")

    def randbytes(size):
        return list(rng.randbytes(size))

    sizes = [1, 2, 4, 8, 8, 8, 8, 8] * 4
    left = [randbytes(256) for _ in sizes]
    right = [randbytes(256) for _ in sizes]
    left[-1] = right[-1] = [255] * 256
    vector("dot_a", "uint8_t", left)
    vector("dot_b", "uint8_t", right)
    vector("dot_sizes", "uint8_t", sizes)
    vector("dot_expected", "uint32_t", [
        sum(x*y for x, y in zip(a[:32*n], b[:32*n])) & 0xffffff
        for a, b, n in zip(left, right, sizes)
    ])
    packed = [randbytes(16) for _ in range(48)]
    luts = [randbytes(16) for _ in packed]
    luts[-1] = [255] * 16
    decoded = [[table[n] for byte in data for n in (byte & 15, byte >> 4)]
               for data, table in zip(packed, luts)]
    vector("decode_packed", "uint8_t", packed)
    vector("decode_lut", "uint8_t", luts)
    vector("decode_expected", "uint8_t", decoded)
    vector("decode_sum", "uint16_t", list(map(sum, decoded)))

    payload = b"".join((bundle / f"S3W{i:02}.8xv").read_bytes()[74:-2] for i in range(2))
    if len(payload) != 130000:
        raise ValueError("Unexpected Stage 3 archive chunk size")
    activation = [rng.randrange(-32768, 32768) for _ in range(256)]
    vector("activation", "int16_t", activation)
    lines.append("static const struct { const char *name; uint16_t row; int32_t acc; uint8_t shift; } rows[] = {")
    for name, indexes in {"class_head": [0, 2, 31], "mlps.0.down.1": [0, 1, 196, 197, 198, 253, 255],
                          "final_norm": [0]}.items():
        match = re.search(r'\{"' + re.escape(name) + r'", (\d+)u, (\d+)u, 256u, (\d+)u, (\d+)u\}', layout)
        offset, count, shift, grouped = map(int, match.groups())
        for row in indexes:
            if grouped:
                packed_row = payload[offset+row*128:offset+(row+1)*128]
                step_start = offset + count*128 + row*8
                codes = [n if n < 8 else n-16 for byte in packed_row for n in (byte & 15, byte >> 4)]
                weights = [max(-127, min(127, value * payload[step_start+i//32]))
                           for i, value in enumerate(codes)]
            else:
                raw = payload[offset+row*256:offset+(row+1)*256]
                weights = [byte if byte < 128 else byte-256 for byte in raw]
            acc = sum(x*w for x, w in zip(activation, weights))
            lines.append(f'{{"{name}", {row}, {acc}, {shift}}},')
    return "\n".join([*lines, "};", ""])
