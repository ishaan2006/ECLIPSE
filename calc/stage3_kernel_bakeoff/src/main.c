/* S3KERN: E035 five-arm 256x256 signed ternary matrix bake-off. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../eclipse_common/eclipse_cycle_timer.h"
#include "../../eclipse_common/eclipse_result_block.h"
#include "../../eclipse_common/eclipse_archive_payload.h"

#define WIDTH 256
#define BIT_GROUPS 32
#define FIVE_GROUPS 52
#define FOUR_GROUPS 64
#define SPARSE_COLUMN_CAPACITY 64
#define REPS 31

static const volatile uint8_t *weight_payload[2];
static const volatile uint8_t *activation_payload;
static const volatile uint8_t *expected_payload;
static int8_t activations[WIDTH];
static int16_t row_sums[WIDTH];
static int32_t outputs[WIDTH];
static int16_t subset_table[256] __attribute__((aligned(256)));
static uint8_t sparse_rows[WIDTH][SPARSE_COLUMN_CAPACITY];
static uint8_t sparse_negative_mask[WIDTH][SPARSE_COLUMN_CAPACITY / 8];
static uint8_t sparse_counts[WIDTH];
static uint32_t samples[5][REPS];
static volatile int32_t sink;

const uint8_t *mlt_row_pointer;
const uint8_t *mlt_activation_pointer;
unsigned int mlt_element_count;
unsigned int dot_row_mlt_sum(void);

static int32_t read_i32(const volatile uint8_t *p) {
    return (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

static const volatile uint8_t *encoded_weight(unsigned int row, unsigned int column) {
    return weight_payload[row / 128] + (row % 128) * WIDTH + column;
}

static int8_t weight_at(unsigned int row, unsigned int column) {
    return (int8_t)((int)*encoded_weight(row, column) - 128);
}

static bool load_data(void) {
    if (!find_archived_appvar_payload("T10W0", &weight_payload[0]) ||
        !find_archived_appvar_payload("T10W1", &weight_payload[1]) ||
        !find_archived_appvar_payload("T10A", &activation_payload) ||
        !find_archived_appvar_payload("T10GO", &expected_payload)) {
        eclipse_fatal_error("E035 AppVar missing", 0);
        return false;
    }
    for (unsigned int i = 0; i < WIDTH; ++i) activations[i] = (int8_t)((int)activation_payload[i] - 128);
    memset(row_sums, 0, sizeof(row_sums));
    memset(sparse_counts, 0, sizeof(sparse_counts));
    memset(sparse_negative_mask, 0, sizeof(sparse_negative_mask));
    for (unsigned int column = 0; column < WIDTH; ++column) {
        for (unsigned int row = 0; row < WIDTH; ++row) {
            int8_t value = weight_at(row, column);
            if (value) {
                row_sums[row] += value;
                uint8_t slot = sparse_counts[column];
                if (slot >= SPARSE_COLUMN_CAPACITY) {
                    eclipse_fatal_error("sparse cap exceeded", column);
                    return false;
                }
                sparse_rows[column][slot] = (uint8_t)row;
                if (value < 0) sparse_negative_mask[column][slot / 8] |= (uint8_t)(1u << (slot % 8));
                sparse_counts[column]++;
            }
        }
    }
    return true;
}

static void clear_outputs(void) { memset(outputs, 0, sizeof(outputs)); }

static void run_bitplane(void) {
    clear_outputs();
    for (unsigned int group = 0; group < BIT_GROUPS; ++group) {
        subset_table[0] = 0;
        for (unsigned int mask = 1; mask < 256; ++mask) {
            unsigned int bit = 0;
            while (((mask >> bit) & 1u) == 0) ++bit;
            subset_table[mask] = subset_table[mask & (mask - 1)] + activations[group * 8 + bit];
        }
        for (unsigned int row = 0; row < WIDTH; ++row) {
            uint8_t plus = 0, minus = 0;
            for (unsigned int bit = 0; bit < 8; ++bit) {
                int8_t w = weight_at(row, group * 8 + bit);
                if (w > 0) plus |= (uint8_t)(1u << bit);
                else if (w < 0) minus |= (uint8_t)(1u << bit);
            }
            outputs[row] += subset_table[plus] - subset_table[minus];
        }
    }
    sink = outputs[0];
}

static void run_five_trit(void) {
    clear_outputs();
    for (unsigned int group = 0; group < FIVE_GROUPS; ++group) {
        for (unsigned int code = 0; code < 243; ++code) {
            unsigned int digits = code; int32_t sum = 0;
            for (unsigned int slot = 0; slot < 5; ++slot) {
                unsigned int trit = digits % 3; digits /= 3;
                unsigned int column = group * 5 + slot;
                if (column < WIDTH) sum += ((int)trit - 1) * activations[column];
            }
            subset_table[code] = sum;
        }
        for (unsigned int row = 0; row < WIDTH; ++row) {
            unsigned int code = 0, place = 1;
            for (unsigned int slot = 0; slot < 5; ++slot) {
                unsigned int column = group * 5 + slot;
                unsigned int digit = column < WIDTH ? (unsigned int)(weight_at(row, column) + 1) : 1u;
                code += digit * place; place *= 3;
            }
            outputs[row] += subset_table[code];
        }
    }
    sink = outputs[0];
}

static void run_four_trit(void) {
    clear_outputs();
    for (unsigned int group = 0; group < FOUR_GROUPS; ++group) {
        for (unsigned int code = 0; code < 81; ++code) {
            unsigned int digits = code; int32_t sum = 0;
            for (unsigned int slot = 0; slot < 4; ++slot) {
                unsigned int trit = digits % 3; digits /= 3;
                sum += ((int)trit - 1) * activations[group * 4 + slot];
            }
            subset_table[code] = sum;
        }
        for (unsigned int row = 0; row < WIDTH; ++row) {
            unsigned int code = 0, place = 1;
            for (unsigned int slot = 0; slot < 4; ++slot) {
                code += (unsigned int)(weight_at(row, group * 4 + slot) + 1) * place;
                place *= 3;
            }
            outputs[row] += subset_table[code];
        }
    }
    sink = outputs[0];
}


static void dispatch_add_row(uint8_t row, int32_t value) {
    switch (row) {
        case 0: outputs[0] += value; break;
        case 1: outputs[1] += value; break;
        case 2: outputs[2] += value; break;
        case 3: outputs[3] += value; break;
        case 4: outputs[4] += value; break;
        case 5: outputs[5] += value; break;
        case 6: outputs[6] += value; break;
        case 7: outputs[7] += value; break;
        case 8: outputs[8] += value; break;
        case 9: outputs[9] += value; break;
        case 10: outputs[10] += value; break;
        case 11: outputs[11] += value; break;
        case 12: outputs[12] += value; break;
        case 13: outputs[13] += value; break;
        case 14: outputs[14] += value; break;
        case 15: outputs[15] += value; break;
        case 16: outputs[16] += value; break;
        case 17: outputs[17] += value; break;
        case 18: outputs[18] += value; break;
        case 19: outputs[19] += value; break;
        case 20: outputs[20] += value; break;
        case 21: outputs[21] += value; break;
        case 22: outputs[22] += value; break;
        case 23: outputs[23] += value; break;
        case 24: outputs[24] += value; break;
        case 25: outputs[25] += value; break;
        case 26: outputs[26] += value; break;
        case 27: outputs[27] += value; break;
        case 28: outputs[28] += value; break;
        case 29: outputs[29] += value; break;
        case 30: outputs[30] += value; break;
        case 31: outputs[31] += value; break;
        case 32: outputs[32] += value; break;
        case 33: outputs[33] += value; break;
        case 34: outputs[34] += value; break;
        case 35: outputs[35] += value; break;
        case 36: outputs[36] += value; break;
        case 37: outputs[37] += value; break;
        case 38: outputs[38] += value; break;
        case 39: outputs[39] += value; break;
        case 40: outputs[40] += value; break;
        case 41: outputs[41] += value; break;
        case 42: outputs[42] += value; break;
        case 43: outputs[43] += value; break;
        case 44: outputs[44] += value; break;
        case 45: outputs[45] += value; break;
        case 46: outputs[46] += value; break;
        case 47: outputs[47] += value; break;
        case 48: outputs[48] += value; break;
        case 49: outputs[49] += value; break;
        case 50: outputs[50] += value; break;
        case 51: outputs[51] += value; break;
        case 52: outputs[52] += value; break;
        case 53: outputs[53] += value; break;
        case 54: outputs[54] += value; break;
        case 55: outputs[55] += value; break;
        case 56: outputs[56] += value; break;
        case 57: outputs[57] += value; break;
        case 58: outputs[58] += value; break;
        case 59: outputs[59] += value; break;
        case 60: outputs[60] += value; break;
        case 61: outputs[61] += value; break;
        case 62: outputs[62] += value; break;
        case 63: outputs[63] += value; break;
        case 64: outputs[64] += value; break;
        case 65: outputs[65] += value; break;
        case 66: outputs[66] += value; break;
        case 67: outputs[67] += value; break;
        case 68: outputs[68] += value; break;
        case 69: outputs[69] += value; break;
        case 70: outputs[70] += value; break;
        case 71: outputs[71] += value; break;
        case 72: outputs[72] += value; break;
        case 73: outputs[73] += value; break;
        case 74: outputs[74] += value; break;
        case 75: outputs[75] += value; break;
        case 76: outputs[76] += value; break;
        case 77: outputs[77] += value; break;
        case 78: outputs[78] += value; break;
        case 79: outputs[79] += value; break;
        case 80: outputs[80] += value; break;
        case 81: outputs[81] += value; break;
        case 82: outputs[82] += value; break;
        case 83: outputs[83] += value; break;
        case 84: outputs[84] += value; break;
        case 85: outputs[85] += value; break;
        case 86: outputs[86] += value; break;
        case 87: outputs[87] += value; break;
        case 88: outputs[88] += value; break;
        case 89: outputs[89] += value; break;
        case 90: outputs[90] += value; break;
        case 91: outputs[91] += value; break;
        case 92: outputs[92] += value; break;
        case 93: outputs[93] += value; break;
        case 94: outputs[94] += value; break;
        case 95: outputs[95] += value; break;
        case 96: outputs[96] += value; break;
        case 97: outputs[97] += value; break;
        case 98: outputs[98] += value; break;
        case 99: outputs[99] += value; break;
        case 100: outputs[100] += value; break;
        case 101: outputs[101] += value; break;
        case 102: outputs[102] += value; break;
        case 103: outputs[103] += value; break;
        case 104: outputs[104] += value; break;
        case 105: outputs[105] += value; break;
        case 106: outputs[106] += value; break;
        case 107: outputs[107] += value; break;
        case 108: outputs[108] += value; break;
        case 109: outputs[109] += value; break;
        case 110: outputs[110] += value; break;
        case 111: outputs[111] += value; break;
        case 112: outputs[112] += value; break;
        case 113: outputs[113] += value; break;
        case 114: outputs[114] += value; break;
        case 115: outputs[115] += value; break;
        case 116: outputs[116] += value; break;
        case 117: outputs[117] += value; break;
        case 118: outputs[118] += value; break;
        case 119: outputs[119] += value; break;
        case 120: outputs[120] += value; break;
        case 121: outputs[121] += value; break;
        case 122: outputs[122] += value; break;
        case 123: outputs[123] += value; break;
        case 124: outputs[124] += value; break;
        case 125: outputs[125] += value; break;
        case 126: outputs[126] += value; break;
        case 127: outputs[127] += value; break;
        case 128: outputs[128] += value; break;
        case 129: outputs[129] += value; break;
        case 130: outputs[130] += value; break;
        case 131: outputs[131] += value; break;
        case 132: outputs[132] += value; break;
        case 133: outputs[133] += value; break;
        case 134: outputs[134] += value; break;
        case 135: outputs[135] += value; break;
        case 136: outputs[136] += value; break;
        case 137: outputs[137] += value; break;
        case 138: outputs[138] += value; break;
        case 139: outputs[139] += value; break;
        case 140: outputs[140] += value; break;
        case 141: outputs[141] += value; break;
        case 142: outputs[142] += value; break;
        case 143: outputs[143] += value; break;
        case 144: outputs[144] += value; break;
        case 145: outputs[145] += value; break;
        case 146: outputs[146] += value; break;
        case 147: outputs[147] += value; break;
        case 148: outputs[148] += value; break;
        case 149: outputs[149] += value; break;
        case 150: outputs[150] += value; break;
        case 151: outputs[151] += value; break;
        case 152: outputs[152] += value; break;
        case 153: outputs[153] += value; break;
        case 154: outputs[154] += value; break;
        case 155: outputs[155] += value; break;
        case 156: outputs[156] += value; break;
        case 157: outputs[157] += value; break;
        case 158: outputs[158] += value; break;
        case 159: outputs[159] += value; break;
        case 160: outputs[160] += value; break;
        case 161: outputs[161] += value; break;
        case 162: outputs[162] += value; break;
        case 163: outputs[163] += value; break;
        case 164: outputs[164] += value; break;
        case 165: outputs[165] += value; break;
        case 166: outputs[166] += value; break;
        case 167: outputs[167] += value; break;
        case 168: outputs[168] += value; break;
        case 169: outputs[169] += value; break;
        case 170: outputs[170] += value; break;
        case 171: outputs[171] += value; break;
        case 172: outputs[172] += value; break;
        case 173: outputs[173] += value; break;
        case 174: outputs[174] += value; break;
        case 175: outputs[175] += value; break;
        case 176: outputs[176] += value; break;
        case 177: outputs[177] += value; break;
        case 178: outputs[178] += value; break;
        case 179: outputs[179] += value; break;
        case 180: outputs[180] += value; break;
        case 181: outputs[181] += value; break;
        case 182: outputs[182] += value; break;
        case 183: outputs[183] += value; break;
        case 184: outputs[184] += value; break;
        case 185: outputs[185] += value; break;
        case 186: outputs[186] += value; break;
        case 187: outputs[187] += value; break;
        case 188: outputs[188] += value; break;
        case 189: outputs[189] += value; break;
        case 190: outputs[190] += value; break;
        case 191: outputs[191] += value; break;
        case 192: outputs[192] += value; break;
        case 193: outputs[193] += value; break;
        case 194: outputs[194] += value; break;
        case 195: outputs[195] += value; break;
        case 196: outputs[196] += value; break;
        case 197: outputs[197] += value; break;
        case 198: outputs[198] += value; break;
        case 199: outputs[199] += value; break;
        case 200: outputs[200] += value; break;
        case 201: outputs[201] += value; break;
        case 202: outputs[202] += value; break;
        case 203: outputs[203] += value; break;
        case 204: outputs[204] += value; break;
        case 205: outputs[205] += value; break;
        case 206: outputs[206] += value; break;
        case 207: outputs[207] += value; break;
        case 208: outputs[208] += value; break;
        case 209: outputs[209] += value; break;
        case 210: outputs[210] += value; break;
        case 211: outputs[211] += value; break;
        case 212: outputs[212] += value; break;
        case 213: outputs[213] += value; break;
        case 214: outputs[214] += value; break;
        case 215: outputs[215] += value; break;
        case 216: outputs[216] += value; break;
        case 217: outputs[217] += value; break;
        case 218: outputs[218] += value; break;
        case 219: outputs[219] += value; break;
        case 220: outputs[220] += value; break;
        case 221: outputs[221] += value; break;
        case 222: outputs[222] += value; break;
        case 223: outputs[223] += value; break;
        case 224: outputs[224] += value; break;
        case 225: outputs[225] += value; break;
        case 226: outputs[226] += value; break;
        case 227: outputs[227] += value; break;
        case 228: outputs[228] += value; break;
        case 229: outputs[229] += value; break;
        case 230: outputs[230] += value; break;
        case 231: outputs[231] += value; break;
        case 232: outputs[232] += value; break;
        case 233: outputs[233] += value; break;
        case 234: outputs[234] += value; break;
        case 235: outputs[235] += value; break;
        case 236: outputs[236] += value; break;
        case 237: outputs[237] += value; break;
        case 238: outputs[238] += value; break;
        case 239: outputs[239] += value; break;
        case 240: outputs[240] += value; break;
        case 241: outputs[241] += value; break;
        case 242: outputs[242] += value; break;
        case 243: outputs[243] += value; break;
        case 244: outputs[244] += value; break;
        case 245: outputs[245] += value; break;
        case 246: outputs[246] += value; break;
        case 247: outputs[247] += value; break;
        case 248: outputs[248] += value; break;
        case 249: outputs[249] += value; break;
        case 250: outputs[250] += value; break;
        case 251: outputs[251] += value; break;
        case 252: outputs[252] += value; break;
        case 253: outputs[253] += value; break;
        case 254: outputs[254] += value; break;
        case 255: outputs[255] += value; break;
        default: break;
    }
}

static void run_active_skip(void) {
    clear_outputs();
    for (unsigned int column = 0; column < WIDTH; ++column) {
        int32_t x = activations[column];
        for (unsigned int slot = 0; slot < sparse_counts[column]; ++slot) {
            unsigned int row = sparse_rows[column][slot];
            int32_t sign = (sparse_negative_mask[column][slot / 8] & (1u << (slot % 8))) ? -1 : 1;
            dispatch_add_row((uint8_t)row, sign * x);
        }
    }
    sink = outputs[0];
}

static void run_mlt_baseline(void) {
    int32_t sum_x = 0;
    for (unsigned int column = 0; column < WIDTH; ++column) sum_x += activations[column];
    for (unsigned int row = 0; row < WIDTH; ++row) {
        const uint8_t *encoded = (const uint8_t *)encoded_weight(row, 0);
        mlt_row_pointer = encoded;
        mlt_activation_pointer = (const uint8_t *)activation_payload;
        mlt_element_count = WIDTH;
        uint32_t product_sum = dot_row_mlt_sum();
        int32_t correction = 128 * ((int32_t)row_sums[row] + sum_x) + 4194304;
        outputs[row] = (int32_t)product_sum - correction;
    }
    sink = outputs[0];
}

static uint32_t compare_expected(void) {
    uint32_t mismatches = 0;
    for (unsigned int row = 0; row < WIDTH; ++row) if (outputs[row] != read_i32(expected_payload + row * 4)) ++mismatches;
    return mismatches;
}

static void sort31(uint32_t *values) {
    for (unsigned int i = 1; i < REPS; ++i) {
        uint32_t value = values[i]; unsigned int j = i;
        while (j > 0 && values[j - 1] > value) { values[j] = values[j - 1]; --j; }
        values[j] = value;
    }
}

static uint32_t measure(void (*kernel)(void), uint32_t *mismatches, unsigned int arm) {
    uint32_t mismatch = 0;
    kernel(); mismatch |= compare_expected();
    for (unsigned int rep = 0; rep < REPS; ++rep) {
        start_32k_tick_timer_on_timer_2(); kernel(); samples[arm][rep] = read_32k_tick_timer_on_timer_2();
        if (compare_expected()) mismatch = 1;
    }
    sort31(samples[arm]); *mismatches = mismatch;
    return samples[arm][REPS / 2];
}

int main(void) {
    eclipse_result_block_begin();
    if (!load_data()) return 1;
    uint32_t mismatch[5] = {0};
    void (*kernels[5])(void) = {run_bitplane, run_five_trit, run_four_trit, run_active_skip, run_mlt_baseline};
    uint32_t medians[5];
    for (unsigned int arm = 0; arm < 5; ++arm) medians[arm] = measure(kernels[arm], &mismatch[arm], arm);
    eclipse_result_block_record("bit_mism", mismatch[0]); eclipse_result_block_record("five_mism", mismatch[1]);
    eclipse_result_block_record("four_mism", mismatch[2]); eclipse_result_block_record("skip_mism", mismatch[3]);
    eclipse_result_block_record("mlt_mism", mismatch[4]);
    eclipse_result_block_record("bit_ticks", medians[0]); eclipse_result_block_record("five_ticks", medians[1]);
    eclipse_result_block_record("four_ticks", medians[2]); eclipse_result_block_record("skip_ticks", medians[3]);
    eclipse_result_block_record("mlt_ticks", medians[4]);
    eclipse_result_block_record("reps", REPS);
    eclipse_result_block_record("bit_min", samples[0][0]); eclipse_result_block_record("bit_max", samples[0][30]);
    eclipse_result_block_record("five_min", samples[1][0]); eclipse_result_block_record("five_max", samples[1][30]);
    eclipse_result_block_record("four_min", samples[2][0]); eclipse_result_block_record("four_max", samples[2][30]);
    eclipse_result_block_record("skip_min", samples[3][0]); eclipse_result_block_record("skip_max", samples[3][30]);
    eclipse_result_block_record("mlt_min", samples[4][0]); eclipse_result_block_record("mlt_max", samples[4][30]);
    eclipse_result_block_record("bit_flash", WIDTH * WIDTH); eclipse_result_block_record("five_flash", WIDTH * WIDTH);
    eclipse_result_block_record("four_flash", WIDTH * WIDTH); eclipse_result_block_record("skip_setup", WIDTH * WIDTH);
    eclipse_result_block_record("mlt_flash", WIDTH * WIDTH);
    eclipse_result_block_finish_save_appvar_and_wait_for_key();
    return 0;
}
