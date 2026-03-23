import numpy as np
import cv2 as cv

# DCT 
def dct_2d(block):
    return cv.dct(block.astype(np.float32))

#IDCT
def idct_2d(block):
    return cv.idct(block.astype(np.float32))

# Quantization Matrix
def get_quantization_matrix(quality):

    Q50 = np.array([
        [16,11,10,16,24,40,51,61],
        [12,12,14,19,26,58,60,55],
        [14,13,16,24,40,57,69,56],
        [14,17,22,29,51,87,80,62],
        [18,22,37,56,68,109,103,77],
        [24,35,55,64,81,104,113,92],
        [49,64,78,87,103,121,120,101],
        [72,92,95,98,112,100,103,99]
    ])

    if quality < 50:
        scale = 5000 / quality
    else:
        scale = 200 - 2 * quality

    return np.clip((Q50 * scale + 50) / 100, 1, None)

# Padding 
def pad_image_to_block_size(image, block_size=8):

    h, w = image.shape[:2]

    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size

    if len(image.shape) == 2:
        padded = np.pad(image, ((0,pad_h),(0,pad_w)), mode='edge')
    else:
        padded = np.pad(image, ((0,pad_h),(0,pad_w),(0,0)), mode='edge')

    return padded, h, w

# Bit estimation
def estimate_bits(block):

    bits = 0

    for coeff in block.flatten():

        if coeff == 0:
            bits += 1
        else:
            bits += 1 + int(np.log2(abs(coeff)) + 1)

    return bits

# Adaptive JPEG
def process_image(image, quality, importance_map):

    block_size = 8

    padded_image, orig_h, orig_w = pad_image_to_block_size(image, block_size)
    padded_image = padded_image.astype(np.float32)

    processed_image = np.zeros_like(padded_image)

    total_encoded_bits = 0

    h_padded, w_padded = padded_image.shape[:2]

    Q_cache = {}

    if len(padded_image.shape) == 2:
        channels = 1
    else:
        channels = padded_image.shape[2]

    for c in range(channels):

        channel_data = padded_image if channels == 1 else padded_image[:,:,c]

        for i in range(0, h_padded, block_size):
            for j in range(0, w_padded, block_size):

                block = channel_data[i:i+block_size, j:j+block_size]

                if block.shape != (block_size, block_size):
                    continue

                dct_block = dct_2d(block)

                block_importance = importance_map[i:i+block_size, j:j+block_size]
                importance_score = block_importance.mean()

                adaptive_quality = int(quality * (0.5 + importance_score))
                adaptive_quality = max(5, min(100, adaptive_quality))

                if adaptive_quality not in Q_cache:
                    Q_cache[adaptive_quality] = get_quantization_matrix(adaptive_quality).astype(np.float32)

                Q_adaptive = Q_cache[adaptive_quality]

                quantized_block = np.round(dct_block / Q_adaptive)

                total_encoded_bits += estimate_bits(quantized_block)

                dequantized = quantized_block * Q_adaptive

                reconstructed = idct_2d(dequantized)

                reconstructed = np.clip(reconstructed, 0, 255)

                if channels == 1:
                    processed_image[i:i+block_size, j:j+block_size] = reconstructed
                else:
                    processed_image[i:i+block_size, j:j+block_size, c] = reconstructed

    processed_image = processed_image[:orig_h, :orig_w]

    return processed_image.astype(np.uint8), total_encoded_bits

# Standard JPEG
def process_image_standard(image, quality):

    block_size = 8

    padded_image, orig_h, orig_w = pad_image_to_block_size(image, block_size)

    padded_image = padded_image.astype(np.float32)

    processed_image = np.zeros_like(padded_image)

    total_encoded_bits = 0

    Q = get_quantization_matrix(quality).astype(np.float32)

    h_padded, w_padded = padded_image.shape[:2]

    if len(padded_image.shape) == 2:
        channels = 1
    else:
        channels = padded_image.shape[2]

    for c in range(channels):

        channel_data = padded_image if channels == 1 else padded_image[:,:,c]

        for i in range(0, h_padded, block_size):
            for j in range(0, w_padded, block_size):

                block = channel_data[i:i+block_size, j:j+block_size]

                if block.shape != (block_size, block_size):
                    continue

                dct_block = dct_2d(block)

                quantized_block = np.round(dct_block / Q)

                total_encoded_bits += estimate_bits(quantized_block)

                dequantized = quantized_block * Q

                reconstructed = idct_2d(dequantized)

                reconstructed = np.clip(reconstructed, 0, 255)

                if channels == 1:
                    processed_image[i:i+block_size, j:j+block_size] = reconstructed
                else:
                    processed_image[i:i+block_size, j:j+block_size, c] = reconstructed

    processed_image = processed_image[:orig_h, :orig_w]

    return processed_image.astype(np.uint8), total_encoded_bits

# RMSE
def calculate_rmse(original, reconstructed):

    return np.sqrt(((original - reconstructed) ** 2).mean())