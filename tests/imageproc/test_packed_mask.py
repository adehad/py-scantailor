"""A packed mask gives back the mask it was made from."""

import numpy as np
import pytest

from scantailor.imageproc.packed_mask import PackedMask


@pytest.mark.parametrize("width", [0, 1, 7, 8, 9, 65])
def test_a_mask_of_any_width_comes_back_from_its_bits(width):
    mask = np.random.default_rng(width).random((5, width)) > 0.5

    packed = PackedMask.of(mask)

    assert packed.shape == mask.shape
    assert packed.bits.nbytes == 5 * -(-width // 8)
    np.testing.assert_array_equal(packed.unpacked(), mask)
    np.testing.assert_array_equal(packed.bilevel(), mask * 255)


@pytest.mark.parametrize("width", [0, 1, 7, 8, 9, 65])
def test_an_inverted_mask_has_the_bits_of_the_opposite_mask(width):
    mask = np.random.default_rng(width).random((5, width)) > 0.5

    inverted = ~PackedMask.of(mask)

    assert inverted.shape == mask.shape
    np.testing.assert_array_equal(inverted.bits, PackedMask.of(~mask).bits)
