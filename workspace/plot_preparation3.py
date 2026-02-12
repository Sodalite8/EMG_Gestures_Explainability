import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import common.constants as C
from common.signal_utils import cwt_freq


SUBJECT_ID: int = 39


def plot_colormesh(
    x: np.ndarray, 
    y: np.ndarray, 
    z: np.ndarray, 
    save_path: str, 
    fig_size: tuple[int, int] = (4, 3), 
    fig_format: str = "png", 
    fig_dpi: int = 300, 
    fig_pad_inches: float = 0.04, 
    n_cols: int | None = None, 
    channel_titles: list[str] | None = None, 
    x_label: str | None = None, 
    y_label: str | None = None, 
    z_colorbar_label: str | None = None, 
    fig_title: str | None = None
) -> None:
    
    if x.ndim != 1:
        raise ValueError("Input array x must be 1-dimensional.")
    
    if y.ndim != 1:
        raise ValueError("Input array y must be 1-dimensional.")
    
    if fig_size[0] <= 0 or fig_size[1] <= 0:
        raise ValueError("Figure size dimensions must be positive.")
    
    if z.ndim == 2:
        is_single_channel = True
    
    elif z.ndim == 3:
        is_single_channel: bool = False
        
        if n_cols is None:
            raise ValueError("Number of columns must be specified for multi-channel data.")
        
        if n_cols <= 0:
            raise ValueError("Number of columns must be a positive integer.")
        
        if channel_titles is None:
            raise ValueError("Channel titles must be specified for multi-channel data.")
        
        if z.shape[0] != len(channel_titles):
            raise ValueError("Length of channel_titles must match number of channels in z.")
    
    else:
        raise ValueError("Input array z must be 2-dimensional or 3-dimensional.")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    title_fontsize: int = 11
    label_fontsize: int = 10
    tick_fontsize: int = 9
    tick_length_major: float = 6.0
    tick_width_major: float = 1.2
    tick_length_minor: float = 4.0
    tick_width_minor: float = 0.8
    
    global_min: float = np.min(z)
    global_max: float = np.max(z)
    
    if is_single_channel:
        fig, ax = plt.subplots(
            figsize=fig_size, 
            constrained_layout=True
        )
        
        im = ax.pcolormesh(
            x, 
            y, 
            z, 
            shading="auto", 
            cmap="viridis"
        )
        
        ax.set_yscale("log")
        
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.get_major_formatter().set_scientific(False)
        ax.yaxis.get_major_formatter().set_useOffset(False)
        
        ax.tick_params(
            axis="both", 
            which="major", 
            labelsize=tick_fontsize, 
            length=tick_length_major, 
            width=tick_width_major, 
            direction="out"
        )
        ax.tick_params(
            axis="both", 
            which="minor", 
            labelsize=tick_fontsize, 
            length=tick_length_minor, 
            width=tick_width_minor, 
            direction="out"
        )
        
        if x_label is not None:
            ax.set_xlabel(x_label, fontsize=label_fontsize)
        if y_label is not None:
            ax.set_ylabel(y_label, fontsize=label_fontsize)
        
        cbar = fig.colorbar(im, ax=ax, label=z_colorbar_label)
        cbar.ax.tick_params(
            labelsize=tick_fontsize,
            length=tick_length_major, 
            width=tick_width_major,
            direction="out"
        )
        if z_colorbar_label is not None:
            cbar.set_label(z_colorbar_label, fontsize=label_fontsize)
    
    else:
        n_channels: int = z.shape[0]
        n_rows: int = np.ceil(n_channels / n_cols).astype(int)
        
        fig, axes = plt.subplots(
            nrows=n_rows, 
            ncols=n_cols, 
            figsize=fig_size, 
            constrained_layout=True
        )
        
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        else:
            axes = axes.reshape(n_rows, n_cols)
        
        for i in range(n_rows):
            for j in range(n_cols):
                channel_idx = i * n_cols + j
                ax = axes[i, j]

                if channel_idx >= n_channels:
                    ax.axis("off")
                    continue
                
                im = ax.pcolormesh(
                    x, 
                    y, 
                    z[channel_idx], 
                    shading="auto", 
                    cmap="viridis", 
                    vmin=global_min, 
                    vmax=global_max
                )
                
                ax.set_yscale("log")
                
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.yaxis.get_major_formatter().set_scientific(False)
                ax.yaxis.get_major_formatter().set_useOffset(False)
                
                ax.tick_params(
                    axis="both", 
                    which="major", 
                    labelsize=tick_fontsize, 
                    length=tick_length_major, 
                    width=tick_width_major, 
                    direction="out"
                )
                ax.tick_params(
                    axis="both", 
                    which="minor", 
                    labelsize=tick_fontsize, 
                    length=tick_length_minor, 
                    width=tick_width_minor, 
                    direction="out"
                )
                
                if i == n_rows - 1 and x_label is not None:
                    ax.set_xlabel(x_label, fontsize=label_fontsize)
                if j == 0 and y_label is not None:
                    ax.set_ylabel(y_label, fontsize=label_fontsize)
                
                ax.set_title(channel_titles[channel_idx], fontsize=label_fontsize)
        
        cbar = fig.colorbar(im, ax=axes)
        cbar.ax.tick_params(
            labelsize=tick_fontsize,
            length=tick_length_major, 
            width=tick_width_major,
            direction="out"
        )
        if z_colorbar_label is not None:
            cbar.set_label(z_colorbar_label, fontsize=label_fontsize)
    
    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=title_fontsize)
    
    fig.savefig(
        save_path, 
        format=fig_format, 
        dpi=fig_dpi, 
        bbox_inches="tight", 
        pad_inches=fig_pad_inches
    )
    plt.close(fig)


def main():
    if not os.path.exists(C.PROCESSED_DATA_DIR3):
        raise FileNotFoundError(
            f"Processed data of directory not found: {C.PROCESSED_DATA_DIR3}"
        )
    
    os.makedirs(C.FIGURE_DIR3, exist_ok=True)
    
    print(f"==== Preparation 3 Figures ====")
    
    for subject_id in C.TEST_SUBJECT_IDS:
        print(f"==== Subject {subject_id} ====")
        
        input_path: str = os.path.join(
            C.PROCESSED_DATA_DIR3, 
            f"S{subject_id}.npz"
        )
        
        print(f"Loading preparation 3 data from {input_path}...")

        loaded_file = np.load(input_path, allow_pickle=True)

        emg_power_segments: np.ndarray = loaded_file["emg_power_segments"]
        labels: np.ndarray = loaded_file["labels"]
        counts: np.ndarray = loaded_file["counts"]
        interval_indices: np.ndarray = loaded_file["interval_indices"]

        for segment_id, segment in enumerate(emg_power_segments):
            save_path: str = os.path.join(
                C.FIGURE_DIR3, 
                f"S{subject_id}_{C.TARGET_LABEL_NAMES_SMALL[labels[segment_id]]}_C{counts[segment_id]}_prep3.png"
            )

            print(f"Plotting scalogram {segment_id + 1}/{emg_power_segments.shape[0]} to {save_path}...")

            t: np.ndarray = np.linspace(
                0, 
                (interval_indices[segment_id, 1] - interval_indices[segment_id, 0]) / C.FS, 
                segment.shape[1]
            )

            f: np.ndarray = cwt_freq(
                f_min=C.EMG_CWT_F_MIN, 
                f_max=C.EMG_CWT_F_MAX, 
                f_num=C.EMG_CWT_F_NUM, 
                use_log_scale=True
            )

            plot_colormesh(
                x=t, 
                y=f, 
                z=segment.transpose(2, 0, 1), 
                save_path=save_path, 
                fig_size=(9.2, 2), 
                fig_pad_inches=0.02, 
                n_cols=4, 
                channel_titles=C.TARGET_EMG_CHANNEL_NAMES_SHORT, 
                x_label="Time (s)", 
                y_label="Frequency (Hz)", 
                z_colorbar_label="Normalized Power"
            )


if __name__ == "__main__":
    main()
