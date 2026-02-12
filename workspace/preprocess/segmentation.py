import numpy as np


def extract_movement_intervals(
    emg_signals: np.ndarray, 
    stimulus: np.ndarray, 
    repetition: np.ndarray
) -> tuple[list[np.ndarray], list[int], list[int], list[np.ndarray]]:
    if emg_signals.shape[0] != stimulus.shape[0]:
        raise ValueError("Signal Length Mismatch: EMG and Stimulus.")
    
    if emg_signals.shape[0] != repetition.shape[0]:
        raise ValueError("Signal Length Mismatch: EMG and Repetition.")
    
    stimulus_bin: np.ndarray = (stimulus > 0).astype(np.int64)
    stimulus_bin = np.concatenate(([0], stimulus_bin, [0]))
    stimulus_diff: np.ndarray = np.diff(stimulus_bin)
    
    start_indices: np.ndarray = np.where(stimulus_diff == 1)[0]
    end_indices: np.ndarray = np.where(stimulus_diff == -1)[0]
    
    emg_segment_list: list[np.ndarray] = []
    label_list: list[int] = []
    count_list: list[int] = []
    interval_index_list: list[np.ndarray] = []
    
    for start, end in zip(start_indices, end_indices):
        emg_segment_list.append(emg_signals[start:end, :])
        label_list.append(stimulus[start])
        count_list.append(repetition[start])
        interval_index_list.append(np.array([start, end], dtype=np.int64))
    
    if len(emg_segment_list) == 0:
        print("Warning: No movement intervals extracted.")
    
    return emg_segment_list, label_list, count_list, interval_index_list
