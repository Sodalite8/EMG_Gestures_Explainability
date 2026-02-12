import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common.constants as C
from common.signal_utils import cwt_freq


SUBJECT_ID: int = 1


def main():
    if not os.path.exists(C.PROCESSED_DATA_DIR2):
        raise RuntimeError(
            f"Processed data directory not found: {C.PROCESSED_DATA_DIR2}"
        )
    
    os.makedirs(C.FIGURE_DIR2, exist_ok=True)
    
    print("Loading preparation 2 data...")
    
    input_path: str = os.path.join(
        C.PROCESSED_DATA_DIR2, 
        f"S{SUBJECT_ID}.npz"
    )
    
    loaded_file = np.load(input_path, allow_pickle=True)
    
    emg_power_segments: np.ndarray = loaded_file["emg_power_segments"]
    labels: np.ndarray = loaded_file["labels"]
    counts: np.ndarray = loaded_file["counts"]
    interval_indices: np.ndarray = loaded_file["interval_indices"]
    
    print("Plotting preparation 2 figures...")
    
    for segment_id, segment in enumerate(emg_power_segments):
        print(f"  Segment {segment_id + 1}/{emg_power_segments.shape[0]}")
        
        t: np.ndarray = np.arange(segment.shape[1]) / C.FS
        f: np.ndarray = cwt_freq(
            f_min=C.EMG_CWT_F_MIN, 
            f_max=C.EMG_CWT_F_MAX, 
            f_num=C.EMG_CWT_F_NUM, 
            use_log_scale=True
        )
        global_min: float = np.min(segment)
        global_max: float = np.max(segment)
        
        fig, axes = plt.subplots(
            2, 
            2, 
            figsize=(12, 8), 
            sharex=True, 
            sharey=True, 
            constrained_layout=True
        )
        
        for i in range(2):
            for j in range(2):
                ax = axes[i, j]
                ch_id = i * 2 + j
                
                im = ax.pcolormesh(
                    t, 
                    f, 
                    segment[:, :, ch_id], 
                    shading="auto", 
                    cmap="jet", 
                    vmin=global_min, 
                    vmax=global_max
                )
                ax.set_yscale("log")
                ax.set_title(f"Channel {C.TARGET_EMG_CHANNEL_IDS[ch_id]}")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Frequency (Hz)")
        fig.suptitle(
            f"Subject {SUBJECT_ID} - Label {labels[segment_id]} - Count {counts[segment_id]} - Preparation 2"
        )
        fig.colorbar(im, ax=axes, label="Power (dB)")
        
        output_path: str = os.path.join(
            C.FIGURE_DIR2, 
            f"S{SUBJECT_ID}_segment{segment_id + 1}.png"
        )
        
        fig.savefig(
            output_path, 
            dpi=300, 
            bbox_inches="tight", 
            pad_inches=0.1
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
