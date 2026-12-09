"""Integer reference for the ternary subset-sum lookup-table kernel (E007 LUT row, manual P3-T03 / P4).

A ternary code w in {-1, 0, +1} for input j of a group is stored as two bit masks per group of `group_size` inputs:
the plus mask has bit j set where w = +1, the minus mask where w = -1. For each group the table holds the sum of the
group's uint8 activations for every subset mask (2^group_size entries). The output is the sum over groups of
table[plus] - table[minus]. The table is built once per input vector and shared by all output rows.
"""
import numpy as np

SUPPORTED_GROUP_SIZES = (2, 3, 4, 5)


def check_group_size(group_size_inputs):
    if group_size_inputs not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"group_size_inputs must be one of {SUPPORTED_GROUP_SIZES}, got {group_size_inputs}")


def encode_ternary_codes_as_plus_and_minus_masks(ternary_codes_out_by_in, group_size_inputs):
    """ternary_codes_out_by_in: int array [outputs, inputs] with values in {-1, 0, +1}.
    Returns (plus_masks, minus_masks), each [outputs, groups] of uint8, bit j = input (group_start + j)."""
    check_group_size(group_size_inputs)
    codes = np.asarray(ternary_codes_out_by_in)
    if not np.isin(codes, (-1, 0, 1)).all():
        raise ValueError("ternary codes must be in {-1, 0, +1}")
    number_of_outputs, number_of_inputs = codes.shape
    if number_of_inputs % group_size_inputs:
        raise ValueError(f"input count {number_of_inputs} is not a multiple of the group size {group_size_inputs}")
    grouped = codes.reshape(number_of_outputs, number_of_inputs // group_size_inputs, group_size_inputs)
    bit_weights = (1 << np.arange(group_size_inputs)).astype(np.int64)
    plus_masks = ((grouped == 1).astype(np.int64) * bit_weights).sum(axis=2).astype(np.uint8)
    minus_masks = ((grouped == -1).astype(np.int64) * bit_weights).sum(axis=2).astype(np.uint8)
    return plus_masks, minus_masks


def build_subset_sum_tables(input_activations_uint8, group_size_inputs):
    """Returns int64 table [groups, 2^group_size]: table[g, mask] = sum of activations in group g whose bit is set."""
    check_group_size(group_size_inputs)
    activations = np.asarray(input_activations_uint8).astype(np.int64)
    if activations.ndim != 1 or activations.size % group_size_inputs:
        raise ValueError("activations must be a 1-D vector whose length is a multiple of the group size")
    number_of_groups = activations.size // group_size_inputs
    grouped = activations.reshape(number_of_groups, group_size_inputs)
    number_of_masks = 1 << group_size_inputs
    tables = np.zeros((number_of_groups, number_of_masks), dtype=np.int64)
    for mask in range(1, number_of_masks):
        lowest_set_bit_index = (mask & -mask).bit_length() - 1
        tables[:, mask] = tables[:, mask & (mask - 1)] + grouped[:, lowest_set_bit_index]
    return tables


def run_ternary_dense_layer_with_subset_sum_lookup_tables(input_activations_uint8, plus_masks, minus_masks,
                                                          group_size_inputs):
    """Integer accumulators [outputs] computed only by table lookups, additions and subtractions."""
    tables = build_subset_sum_tables(input_activations_uint8, group_size_inputs)
    number_of_groups = tables.shape[0]
    if plus_masks.shape[1] != number_of_groups or minus_masks.shape != plus_masks.shape:
        raise ValueError("mask shapes do not match the number of groups")
    group_indices = np.arange(number_of_groups)
    plus_sums = tables[group_indices[None, :], plus_masks.astype(np.int64)].sum(axis=1)
    minus_sums = tables[group_indices[None, :], minus_masks.astype(np.int64)].sum(axis=1)
    return plus_sums - minus_sums


def run_ternary_dense_layer_direct_integer_dot_product(input_activations_uint8, ternary_codes_out_by_in):
    """Direct integer reference: codes @ activations, int64."""
    codes = np.asarray(ternary_codes_out_by_in).astype(np.int64)
    return codes @ np.asarray(input_activations_uint8).astype(np.int64)
