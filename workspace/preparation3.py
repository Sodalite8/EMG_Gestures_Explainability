import os
import numpy as np
import common.constants as C
from preprocess.segment_processing import (
    resize_scalograms_to_fixed_length, 
    normalize_scalograms_z_score
)


def main():
    if not os.path.exists(C.PROCESSED_DATA_DIR2):
        raise FileNotFoundError(
            f"Processed data directory not found: {C.PROCESSED_DATA_DIR2}"
        )
    
    os.makedirs(C.PROCESSED_DATA_DIR3, exist_ok=True)
    
    print("==== Data Preparation Step 3 ====")
    
    for subject_id in C.ALL_SUBJECT_IDS:
        print(f"==== Subject {subject_id} ====")
        
        input_path: str = os.path.join(
            C.PROCESSED_DATA_DIR2, 
            f"S{subject_id}.npz"
        )
        
        print(f"Loading processed data from {input_path}...")
        
        loaded_file = np.load(input_path, allow_pickle=True)
        
        # (Segments)(Frequencies, Time, Channels)
        emg_power_segments: np.ndarray = loaded_file["emg_power_segments"]
        
        # (Segments)
        labels: np.ndarray = loaded_file["labels"]
        counts: np.ndarray = loaded_file["counts"]
        
        # (Segments, 2)
        interval_indices: np.ndarray = loaded_file["interval_indices"]
        
        print(f"Resizing scalograms to fixed length...")
        
        # (Segments)(Frequencies, Time, Channels)
        current_fixed_emg_power_segments: list[np.ndarray] = []
        
        for segment_id, segment in enumerate(emg_power_segments):
            print(f"  Segment {segment_id + 1}/{emg_power_segments.shape[0]}")
            
            # Resize scalogram to target length in time dimension
            fixed_segment: np.ndarray = resize_scalograms_to_fixed_length(
                scalograms=segment, 
                target_length=C.EMG_FIXED_LENGTH
            )
            
            current_fixed_emg_power_segments.append(fixed_segment)
        
        # (Segments, Frequencies, Time, Channels)
        fixed_emg_power_segments: np.ndarray = np.array(
            current_fixed_emg_power_segments, 
            dtype=np.float32
        )
        
        print(f"Normalizing emg power segments...")
        
        # (Segments)(Frequencies, Time, Channels)
        current_normalized_emg_power_segments: list[np.ndarray] = []
        
        for segment_id, segment in enumerate(fixed_emg_power_segments):
            print(f"  Segment {segment_id + 1}/{fixed_emg_power_segments.shape[0]}")
            
            # Normalize each channel independently
            normalized_segment: np.ndarray = normalize_scalograms_z_score(segment)
            
            current_normalized_emg_power_segments.append(normalized_segment)
        
        # (Segments, Frequencies, Time, Channels)
        normalized_emg_power_segments: np.ndarray = np.array(
            current_normalized_emg_power_segments, 
            dtype=np.float32
        )
        
        output_path: str = os.path.join(
            C.PROCESSED_DATA_DIR3, 
            f"S{subject_id}.npz"
        )
        
        print(f"Saving processed data to {output_path}...")
        
        np.savez_compressed(
            output_path,
            emg_power_segments=normalized_emg_power_segments, 
            labels=labels, 
            counts=counts, 
            interval_indices=interval_indices
        )
    
    print("==== Data Preparation Step 3 Completed ====")


if __name__ == "__main__":
    main()
