import numpy as np

def compress_image(image_array: np.ndarray, k: int):
    img_float = image_array.astype(np.float64) / 255.0
    h, w, c = img_float.shape
    compressed_channels = []
    
    for i in range(c):
        channel = img_float[:, :, i]
        U, S, Vt = np.linalg.svd(channel, full_matrices=False)
        
        U_k = U[:, :k]
        S_k = S[:k]
        Vt_k = Vt[:k, :]
        
        compressed_channel = np.dot(U_k * S_k, Vt_k)
        compressed_channels.append(compressed_channel)
    
    compressed_img = np.dstack(compressed_channels)
    compressed_img = np.clip(compressed_img, 0, 1)
    return (compressed_img * 255).astype(np.uint8)

def compress_by_energy(image_array: np.ndarray, energy_threshold: float):
    """
    TODO : Compresses image by keeping enough singular values to retain 
    'energy_threshold' (e.g., 0.95 for 95%) of the original energy.
    """
    img_float = image_array.astype(np.float64) / 255.0
    h, w, c = img_float.shape
    compressed_channels = []
    ks_used = []
    
    for i in range(c):
        channel = img_float[:, :, i]
        U, S, Vt = np.linalg.svd(channel, full_matrices=False)
        squared_singular_values = S ** 2
        total_energy = np.sum(squared_singular_values)
        target_energy = total_energy * energy_threshold
        cumulative_energy = np.cumsum(squared_singular_values)
        k = np.argmax(cumulative_energy >= target_energy) + 1
        ks_used.append(k)
        U_k = U[:, :k]
        S_k = S[:k]
        Vt_k = Vt[:k, :]
        
        compressed_channel = np.dot(U_k * S_k, Vt_k)
        compressed_channels.append(compressed_channel)
        
    compressed_img = np.dstack(compressed_channels)
    compressed_img = np.clip(compressed_img, 0, 1)
    avg_k = int(np.mean(ks_used))
    return (compressed_img * 255).astype(np.uint8), avg_k

def calculate_error_map(original: np.ndarray, compressed: np.ndarray):
    """
    TODO : 
    first we have to compute the absollute difference between original and the compressed 
    and then just return the grayscale error map

    it can be optional tho 
    """
    orig_f = original.astype(np.float32)
    comp_f = compressed.astype(np.float32)
    diff = np.abs(orig_f - comp_f)
    if len(diff.shape) == 3:
        error_map = np.mean(diff, axis=2)
    else:
        error_map = diff
    max_val = np.max(error_map)
    if max_val > 0:
        error_map = (error_map / max_val) * 255
        
    return error_map.astype(np.uint8)