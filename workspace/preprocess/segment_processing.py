import numpy as np
import cv2


def remap_labels(
    labels: np.ndarray, 
    target_label_ids: list[int]
) -> np.ndarray:
    """
    Remap new labels from original labels

    Args:
        labels (np.ndarray): Original labels. (Samples)
        target_label_ids (list[int]): List of target label IDs to be remapped.

    Returns:
        np.ndarray: Remapped labels. (Samples)
    """
    
    # (Samples)
    new_labels: np.ndarray = labels.copy()
    
    # Create mapping from original labels to new consecutive labels
    label_mapping: dict[int, int] = {
        original_label: new_label
        for new_label, original_label in enumerate(target_label_ids)
    }
    
    # Remap labels
    for original_label, new_label in label_mapping.items():
        new_labels[new_labels == original_label] = new_label
    
    return new_labels


def resize_scalograms_to_fixed_length(
    scalograms: np.ndarray, 
    target_length: int
) -> np.ndarray:
    """
    Resize scalograms to fixed length.

    Args:
        scalograms (np.ndarray): 2D or 3D Scalograms to be resized. 
            (Frequencies, Time) or (Frequencies, Time, Channels)
        target_length (int): Target length of time dimension.

    Returns:
        np.ndarray: Fixed length scalograms. Same shape as input except time 
            dimension is changed to target_length. 
            (Frequencies, Target_Length) or (Frequencies, Target_Length, Channels)
    """
    
    if scalograms.ndim not in [2, 3]:
        raise ValueError(
            f"Expected scalograms to have 2 or 3 dimensions, but got {scalograms.ndim}."
        )
    
    if target_length <= 0:
        raise ValueError(
            f"Target length must be a positive integer, but got {target_length}."
        )
    
    # Resize scalograms to target length in time dimension
    # Using cubic interpolation
    # (Frequencies, Time, Channels)
    fixed_scalograms: np.ndarray = cv2.resize(
        src=scalograms, 
        dsize=(target_length, scalograms.shape[0]), 
        interpolation=cv2.INTER_CUBIC
    )
    
    return fixed_scalograms


def normalize_scalograms_z_score(
    scalograms: np.ndarray
) -> np.ndarray:
    """
    Apply z-score normalization to scalograms.

    Args:
        scalograms (np.ndarray): Scalograms to be normalized. 
            (Frequencies, Time) or (Frequencies, Time, Channels)

    Returns:
        np.ndarray: Normalized scalograms with the same shape as input. 
            (Frequencies, Time) or (Frequencies, Time, Channels)
    """
    
    if scalograms.ndim not in [2, 3]:
        raise ValueError(
            f"Expected scalograms to have 2 or 3 dimensions, but got {scalograms.ndim}."
        )
    
    # Avoid division by zero
    EPS: float = 1e-10
    
    mean: float = np.mean(scalograms)
    std: float = np.std(scalograms)
    
    # (Frequencies, Time) or (Frequencies, Time, Channels)
    normalized_scalograms: np.ndarray = (scalograms - mean) / (std + EPS)
    
    return normalized_scalograms
