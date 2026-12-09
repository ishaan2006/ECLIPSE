"""Float32 numpy transcription of run.c forward(); the quality baseline for the integer reference."""
import numpy as np


def rotary_frequencies(config):
    head_dim_of_pair = np.arange(0, config.dim, 2) % config.head_size
    return 1.0 / np.power(10000.0, head_dim_of_pair / config.head_size)


def rmsnorm_float(x, weight):
    mean_square = np.float32(np.sum(x * x) / x.size + np.float32(1e-5))
    return weight * (x / np.sqrt(mean_square))


class FloatLlama:
    def __init__(self, config, tensors, maximum_positions=128):
        self.config, self.t = config, tensors
        self.key_cache = np.zeros((config.n_layers, maximum_positions, config.kv_dim), np.float32)
        self.value_cache = np.zeros_like(self.key_cache)

    def forward(self, token, position):
        c, t = self.config, self.t
        x = t["token_embedding_table"][token].astype(np.float32).copy()
        frequencies = rotary_frequencies(c)
        angles = position * frequencies
        cos_values, sin_values = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
        kv_multiplier = c.n_heads // c.n_kv_heads
        for layer in range(c.n_layers):
            normed = rmsnorm_float(x, t["rms_att_weight"][layer])
            q, k, v = t["wq"][layer] @ normed, t["wk"][layer] @ normed, t["wv"][layer] @ normed
            for vec, count in ((q, c.dim), (k, c.kv_dim)):
                even, odd = vec[0:count:2].copy(), vec[1:count:2].copy()
                pair_count = count // 2
                vec[0:count:2] = even * cos_values[:pair_count] - odd * sin_values[:pair_count]
                vec[1:count:2] = even * sin_values[:pair_count] + odd * cos_values[:pair_count]
            self.key_cache[layer, position], self.value_cache[layer, position] = k, v
            attended = np.zeros(c.dim, np.float32)
            for head in range(c.n_heads):
                kv_head = head // kv_multiplier
                q_head = q[head * c.head_size:(head + 1) * c.head_size]
                keys = self.key_cache[layer, :position + 1, kv_head * c.head_size:(kv_head + 1) * c.head_size]
                values = self.value_cache[layer, :position + 1, kv_head * c.head_size:(kv_head + 1) * c.head_size]
                scores = keys @ q_head / np.sqrt(np.float32(c.head_size))
                weights = np.exp(scores - scores.max())
                weights /= weights.sum()
                attended[head * c.head_size:(head + 1) * c.head_size] = weights @ values
            x = x + t["wo"][layer] @ attended
            normed = rmsnorm_float(x, t["rms_ffn_weight"][layer])
            gate, up = t["w1"][layer] @ normed, t["w3"][layer] @ normed
            x = x + t["w2"][layer] @ ((gate * (1.0 / (1.0 + np.exp(-gate)))) * up)
        x = rmsnorm_float(x, t["rms_final_weight"])
        return t["wcls"] @ x


def generate_greedy_token_ids_float(config, tensors, number_of_tokens, beginning_of_sequence_id=1):
    model, token, produced = FloatLlama(config, tensors), beginning_of_sequence_id, []
    for position in range(number_of_tokens):
        token = int(np.argmax(model.forward(token, position)))
        produced.append(token)
    return produced
