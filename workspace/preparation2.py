import os
import numpy as np
import common.constants as C
from common.signal_utils import cwt_signals


def main():
    if not os.path.exists(C.PROCESSED_DATA_DIR1):
        raise FileNotFoundError(
            f"Processed data directory not found: {C.PROCESSED_DATA_DIR1}"
        )
    
    os.makedirs(C.PROCESSED_DATA_DIR2, exist_ok=True)
    
    print("==== Data Preparation Step 2 ====")
    
    for subject_id in C.ALL_SUBJECT_IDS:
        print(f"==== Subject {subject_id} ====")
        
        input_path: str = os.path.join(
            C.PROCESSED_DATA_DIR1, 
            f"S{subject_id}.npz"
        )
        
        print(f"Loading processed data from {input_path}...")
        
        loaded_file = np.load(input_path, allow_pickle=True)
        
        # (Segments)(Time, Channels)
        emg_segments: np.ndarray = loaded_file["emg_segments"]
        
        # (Segments)
        labels: np.ndarray = loaded_file["labels"]
        counts: np.ndarray = loaded_file["counts"]
        
        # (Segments, 2)
        interval_indices: np.ndarray = loaded_file["interval_indices"]
        
        print(f"Computing scalogram...")
        
        # (Segments)(Frequencies, Time, Channels)
        emg_power_segments: np.ndarray = np.empty((emg_segments.shape[0]), dtype=np.object_)
        
        for segment_id, segment in enumerate(emg_segments):
            print(f"  Segment {segment_id + 1}/{emg_segments.shape[0]}")
            
            # Compute CWT
            # 20 Hz to 450 Hz
            # 128 frequencies
            # Complex morlet wavelet
            # frequencies in log scale
            # (Frequencies, Time, Channels)
            _, amplitude = cwt_signals(
                signals=segment, 
                fs=C.FS, 
                f_min=C.EMG_CWT_F_MIN, 
                f_max=C.EMG_CWT_F_MAX, 
                f_num=C.EMG_CWT_F_NUM, 
                wavelet=C.EMG_CWT_WAVELET, 
                use_log_scale=True
            )
            
            # Convert to dB scale
            # (Frequencies, Time, Channels)
            power_db: np.ndarray = 20 * np.log10(amplitude + 1e-10)
            emg_power_segments[segment_id] = power_db
        
        output_path: str = os.path.join(
            C.PROCESSED_DATA_DIR2, 
            f"S{subject_id}.npz"
        )
        
        print(f"Saving processed data to {output_path}...")
        
        np.savez_compressed(
            output_path, 
            emg_power_segments=emg_power_segments, 
            labels=labels, 
            counts=counts, 
            interval_indices=interval_indices
        )
    
    print("==== Data Preparation Step 2 Completed ====")


if __name__ == "__main__":
    main()
