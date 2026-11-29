

import numpy as np
from PIL import Image

def calculate_bit_accuracy(original_bits, detected_bits):
    original_bits = np.array(original_bits).flatten()
    detected_bits = np.array(detected_bits).flatten()

    assert len(original_bits) == len(detected_bits), \
        "Watermark lengths must be equal"

    matching_bits = np.sum(original_bits == detected_bits)

    bit_accuracy = matching_bits / len(original_bits)

    return bit_accuracy