import os
import numpy as np
import common.constants as C
from preprocess.data_io import load_raw_data
from preprocess.signal_processing import (
    filter_signals_butter_bandpass, 
    normalize_signals_abs_max
)
from preprocess.segmentation import extract_movement_intervals
from preprocess.segment_processing import remap_labels


def main():
    if not os.path.exists(C.RAW_DATA_DIR):
        raise FileNotFoundError(
            f"Raw data directory not found: {C.RAW_DATA_DIR}"
        )
    
    os.makedirs(C.PROCESSED_DATA_DIR1, exist_ok=True)
    
    print("==== Data Preparation Step 1 ====")
    
    for subject_id in C.ALL_SUBJECT_IDS:
        print(f"==== Subject {subject_id} ====")
        
        input_path: str = os.path.join(
            C.RAW_DATA_DIR, 
            f"S{subject_id}_E1_A1.mat"
        )
        
        print(f"Loading raw data from {input_path}...")
        
        # Load raw EMG, stimulus and repetition data
        emg_signals, stimulus, repetition = load_raw_data(
            input_path, 
            emg_channel_ids=C.TARGET_EMG_CHANNEL_IDS
        )
        
        print(f"Filtering EMG signals...")
        
        # Apply Butterworth bandpass filter to EMG signals
        emg_signals_filtered: np.ndarray = filter_signals_butter_bandpass(
            signals=emg_signals, 
            fs=C.FS, 
            lowcut=C.EMG_FILTERING_LOWCUT, 
            highcut=C.EMG_FILTERING_HIGHCUT, 
            order=C.EMG_FILTERING_ORDER
        )
        
        print(f"Normalizing EMG signals...")
        
        # Compute absolute maximum values at specified percentile for normalization
        emg_abs_max: float = np.percentile(
            np.abs(emg_signals_filtered), 
            C.EMG_NORMALIZATION_PERCENTILE, 
            axis=0
        )
        
        # Normalize EMG signals using absolute maximum values
        emg_signals_normalized: np.ndarray = normalize_signals_abs_max(
            signals=emg_signals_filtered, 
            abs_max=emg_abs_max
        )
        
        print(f"Extracting movement intervals...")
        
        # Extract movement intervals from normalized EMG signals
        (
            current_emg_segments, 
            current_labels, 
            current_counts, 
            current_interval_indices
        ) = extract_movement_intervals(
            emg_signals=emg_signals_normalized, 
            stimulus=stimulus, 
            repetition=repetition
        )
        
        emg_segments: np.ndarray = np.array(
            current_emg_segments, 
            dtype=np.object_
        )
        labels: np.ndarray = np.array(
            current_labels, 
            dtype=np.int64
        )
        counts: np.ndarray = np.array(
            current_counts, 
            dtype=np.int64
        )
        interval_indices: np.ndarray = np.array(
            current_interval_indices, 
            dtype=np.int64
        )
        
        # Filter segments to retain only target labels
        target_indices: np.ndarray = np.where(np.isin(
            labels, 
            C.TARGET_LABEL_IDS
        ))[0]
        
        target_emg_segments: np.ndarray = emg_segments[target_indices]
        target_labels: np.ndarray = labels[target_indices]
        target_counts: np.ndarray = counts[target_indices]
        target_interval_indices: np.ndarray = interval_indices[target_indices]
        
        print("Remapping labels to consecutive integers...")
        
        # Remap labels to consecutive integers starting from 0
        new_labels: np.ndarray = remap_labels(
            labels=target_labels, 
            target_label_ids=C.TARGET_LABEL_IDS
        )
        
        output_path: str = os.path.join(
            C.PROCESSED_DATA_DIR1, 
            f"S{subject_id}.npz"
        )
        
        print(f"Saving processed data to {output_path}...")
        
        np.savez_compressed(
            output_path, 
            emg_segments=target_emg_segments, 
            labels=new_labels, 
            counts=target_counts, 
            interval_indices=target_interval_indices
        )
    
    print("==== Data Preparation Step 1 Completed ====")


if __name__ == "__main__":
    main()
