import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common.constants as C


SUBJECT_ID: int = 1


def plot_signals(
    x: np.ndarray, 
    y: np.ndarray, 
    fig_size: tuple[int, int], 
    save_path: str, 
    n_cols: int | None = None, 
    channel_titles: list[str] | None = None, 
    x_label: str | None = None, 
    y_label: str | None = None, 
    fig_title: str | None = None
) -> None:
    
    if x.ndim != 1:
        raise ValueError("Input array x must be 1-dimensional.")
    
    if y.ndim == 1:
        is_single_channel: bool = True
    
    elif y.ndim == 2:
        is_single_channel: bool = False
        
        if n_cols is None:
            n_cols: int = 1
        
        if n_cols <= 0:
            raise ValueError("Number of columns must be a positive integer.")
        
        if channel_titles is None:
            raise ValueError("Channel titles must be specified for multi-channel data.")
        
        if y.shape[0] != len(channel_titles):
            raise ValueError("Length of channel_titles must match number of channels in y.")
        
    else:
        raise ValueError("Input array y must be 1-dimensional or 2-dimensional.")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    title_fontsize: int = 24
    label_fontsize: int = 22
    tick_fontsize: int = 20
    
    if is_single_channel:
        fig, ax = plt.subplots(
            figsize=fig_size, 
            constrained_layout=True
        )
        
        ax.plot(x, y)
        
        if x_label is not None:
            ax.set_xlabel(x_label, fontsize=label_fontsize)
        if y_label is not None:
            ax.set_ylabel(y_label, fontsize=label_fontsize)
        
        ax.tick_params(
            axis="both", 
            which="major", 
            labelsize=tick_fontsize, 
            length=8, 
            width=2, 
            direction="out"
        )
        ax.tick_params(
            axis="both", 
            which="minor", 
            labelsize=tick_fontsize, 
            length=6, 
            width=1.5, 
            direction="out"
        )
    
    else:
        n_channels: int = y.shape[0]
        n_rows: int = np.ceil(n_channels / n_cols).astype(int)
        
        fig, axes = plt.subplots(
            nrows=n_rows, 
            ncols=n_cols, 
            figsize=fig_size,
            sharex=True, 
            sharey=True,
            constrained_layout=True
        )
        
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        else:
            axes = axes.reshape(n_rows, n_cols)
        
        for i in range(n_rows):
            for j in range(n_cols):
                ch_id: int = i * n_cols + j
                ax = axes[i, j]
                
                if ch_id >= n_channels:
                    ax.axis("off")
                    continue
                
                ax.plot(x, y[ch_id])
                
                if i == n_rows - 1 and x_label is not None:
                    ax.set_xlabel(x_label, fontsize=label_fontsize)
                if j == 0 and y_label is not None:
                    ax.set_ylabel(y_label, fontsize=label_fontsize)
                
                ax.tick_params(
                    axis="both", 
                    which="major", 
                    labelsize=tick_fontsize, 
                    length=8, 
                    width=2, 
                    direction="out"
                )
                ax.tick_params(
                    axis="both", 
                    which="minor", 
                    labelsize=tick_fontsize, 
                    length=6, 
                    width=1.5, 
                    direction="out"
                )
                
                ax.set_title(channel_titles[ch_id], fontsize=label_fontsize)
    
    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=title_fontsize)
    
    fig.savefig(
        save_path, 
        dpi=300, 
        bbox_inches="tight", 
        pad_inches=0.1
    )
    plt.close(fig)


def main():
    if not os.path.exists(C.PROCESSED_DATA_DIR1):
        raise RuntimeError(
            f"Processed data directory not found: {C.PROCESSED_DATA_DIR1}"
        )
    
    os.makedirs(C.FIGURE_DIR1, exist_ok=True)
    
    print("Loading preparation 1 data...")
    
    input_path: str = os.path.join(
        C.PROCESSED_DATA_DIR1, 
        f"S{SUBJECT_ID}.npz"
    )
    
    loaded_file = np.load(input_path, allow_pickle=True)
    
    emg_segments: np.ndarray = loaded_file["emg_segments"]
    labels: np.ndarray = loaded_file["labels"]
    counts: np.ndarray = loaded_file["counts"]
    
    print("Plotting preparation 1 figures...")
    
    for segment_id, segment in enumerate(emg_segments):
        print(f"== Segment {segment_id + 1}/{emg_segments.shape[0]} ==")
        
        save_path: str = os.path.join(
            C.FIGURE_DIR1, 
            f"S{SUBJECT_ID}_segment{segment_id + 1}.png"
        )
        
        print(f"Plotting segment to {save_path}...")
        
        t: np.ndarray = np.arange(segment.shape[0]) / C.FS
        
        plot_signals(
            x=t, 
            y=np.transpose(segment, (1, 0)), 
            fig_size=(12, 9), 
            save_path=save_path, 
            n_cols=2, 
            channel_titles=C.TARGET_EMG_CHANNEL_NAMES, 
            x_label="Time (s)", 
            y_label="Normalized Amplitude"
        )


if __name__ == "__main__":
    main()
