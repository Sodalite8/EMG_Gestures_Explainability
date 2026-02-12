import numpy as np
from scipy.io import loadmat


def load_raw_data(
    file_path: str, 
    emg_channel_ids: list[int] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    try:
        data: dict = loadmat(file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load .mat file: {e}")
    
    # (Time, Channels)
    emg: np.ndarray = data["emg"].astype(np.float32)
    
    if emg_channel_ids is not None:
        # Convert to 0-based indexing
        emg_channel_id_array: np.ndarray = np.array(emg_channel_ids) - 1
        emg = emg[:, emg_channel_id_array]
    
    # (Time)
    stimulus: np.ndarray = data["restimulus"].astype(np.int64)
    stimulus = stimulus.flatten()
    
    # (Time)
    repetition: np.ndarray = data["rerepetition"].astype(np.int64)
    repetition = repetition.flatten()

    return emg, stimulus, repetition
