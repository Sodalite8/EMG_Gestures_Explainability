import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients


class PrecisionScalarFormatter(ScalarFormatter):
    def __init__(self, precision, useMathText=True):
        super().__init__(useMathText=useMathText)
        self.precision = precision
    
    
    def __call__(self, x, pos=None):
        if x == 0:
            return f"{0:.{self.precision}f}"
        
        scaled_x = x / (10 ** self.orderOfMagnitude)
        
        return f"{scaled_x:.{self.precision}f}"


class IGExplainer():
    def __init__(
        self, 
        model: nn.Module, 
        device: torch.device, 
        n_steps: int = 200, 
    ):
        """
        Class for explaining model predictions using Integrated Gradients.

        Args:
            model (nn.Module): Neural network model to explain.
            device (torch.device): Device on which computations will be performed.
            n_steps (int, optional): Number of steps for the Integrated Gradients approximation. Defaults to 200.
        """
        
        self.model = model.to(device)
        self.n_steps = n_steps
        self.device = device
    
    
    def explain(
        self, 
        input_data: torch.Tensor, 
        true_label: int, 
        baseline: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Integrated Gradients of input_data about true_label
        using the specified baseline.

        Args:
            input_data (torch.Tensor): Input data to explain model estimations.
                (Channel, Frequency, Time) or (Batch, Channel, Frequency, Time)
            true_label (int): True label index of the input data.
            baseline (torch.Tensor): Baseline input for Integrated Gradients.
                (Channel, Frequency, Time) or (Batch, Channel, Frequency, Time)

        Returns:
            torch.Tensor: Integrated Gradients attributions.
                (Batch, Channel, Frequency, Time)
        """
        
        if input_data.ndim == 3:
            input_data_batch: torch.Tensor = input_data.unsqueeze(0)
        elif input_data.ndim == 4:
            input_data_batch = input_data
        else:
            raise ValueError(
                "Input data must be a 3-dimensional or 4-dimensional tensor."
            )
        
        if baseline.ndim == 3:
            baseline_batch: torch.Tensor = baseline.unsqueeze(0)
        elif baseline.ndim == 4:
            baseline_batch = baseline
        else:
            raise ValueError(
                "Baseline data must be a 3-dimensional or 4-dimensional tensor."
            )
        
        # Move input data tensors to device
        input_data_batch = input_data_batch.to(self.device)
        input_data_batch.requires_grad = True
        
        # Move baseline tensors to device
        baseline_batch = baseline_batch.to(self.device)
        baseline_batch.requires_grad = True
        
        self.model.eval()
        
        # Initialize IntegratedGradients
        ig = IntegratedGradients(self.model)
        
        # Compute attributions
        attr, delta = ig.attribute(
            inputs=input_data_batch, 
            baselines=baseline_batch, 
            target=true_label, 
            n_steps=self.n_steps, 
            return_convergence_delta=True
        )
        
        return attr
    
    
    def plot(
        self, 
        x: np.ndarray, 
        y: np.ndarray, 
        z0: np.ndarray, 
        z1: np.ndarray, 
        save_path: str, 
        fig_size: tuple[int, int] = (4, 3),
        fig_format: str = "png", 
        fig_dpi: int = 300, 
        fig_pad_inches: float = 0.04, 
        plot_mode: str = "normal", 
        z1_threshold_percentile: float | None = None, 
        n_cols: int | None = None, 
        channel_titles: list[str] | None = None, 
        x_label: str | None = None, 
        y_label: str | None = None, 
        z1_colorbar_label: str | None = None, 
        fig_title: str | None = None
    ) -> None:
        """
        Plot input data and IG attributions.

        Args:
            x (np.ndarray): X-axis values for the heatmap.
            y (np.ndarray): Y-axis values for the heatmap.
            z0 (np.ndarray): Input data values for the heatmap.
            z1 (np.ndarray): IG attribution values for the heatmap.
            save_path (str): Path to save the figure.
            fig_size (tuple[int, int]): Size of the figure. Defaults to (4, 3).
            fig_dpi (int, optional): Dots per inch for the saved figure. Defaults to 300.
            fig_pad_inches (float, optional): Padding around the figure when saving. Defaults to 0.04.
            fig_format (str, optional): Format of the saved figure. Defaults to "png".
            plot_mode (str, optional): Plot mode, either "normal" or "absolute". 
                If "absolute", plot absolute values of IG attributions.
                If "normal", plot original IG attributions.
                Defaults to "normal".
            z1_threshold_percentile (float | None, optional): Threshold percentile for masking values in z1. Defaults to None.
            n_cols (int | None, optional): Number of columns for subplots in multi-channel data. Defaults to None.
            channel_titles (list[str] | None, optional): Titles for each channel in multi-channel data. Defaults to None.
            x_label (str | None, optional): Label for the x-axis. Defaults to None.
            y_label (str | None, optional): Label for the y-axis. Defaults to None.
            z1_colorbar_label (str | None, optional): Label for the colorbar of IG attributions. Defaults to None.
            fig_title (str | None, optional): Title of the figure. Defaults to None.
        """
        
        if x.ndim != 1:
            raise ValueError("Input array x must be 1-dimensional.")

        if y.ndim != 1:
            raise ValueError("Input array y must be 1-dimensional.")

        if fig_size[0] <= 0 or fig_size[1] <= 0:
            raise ValueError("Figure size dimensions must be positive.")

        if z0.ndim == 2 and z1.ndim == 2:
            is_single_channel: bool = True

        elif z0.ndim == 3 and z1.ndim == 3:
            is_single_channel: bool = False

            if n_cols is None:
                raise ValueError(
                    "Number of columns must be specified for multi-channel data."
                )

            if n_cols <= 0:
                raise ValueError(
                    "Number of columns must be a positive integer."
                )

            if channel_titles is None:
                raise ValueError(
                    "Channel titles must be specified for multi-channel data."
                )

            if z0.shape[0] != len(channel_titles):
                raise ValueError(
                    "Length of channel_titles must match number of channels in z0."
                )

            if z1.shape[0] != len(channel_titles):
                raise ValueError(
                    "Length of channel_titles must match number of channels in z1."
                )

        else:
            raise ValueError(
                "Input array z0 and z1 must be 2-dimensional or 3-dimensional."
            )
        
        if plot_mode not in ["normal", "absolute"]:
            raise ValueError(
                "plot_mode must be one of 'normal' or 'absolute'."
            )
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        title_fontsize: int = 11
        label_fontsize: int = 10
        tick_fontsize: int = 9
        tick_length_major: float = 6.0
        tick_width_major: float = 1.2
        tick_length_minor: float = 4.0
        tick_width_minor: float = 0.8
        
        if z1_threshold_percentile is None:
            z1_threshold_percentile: float = 0.0
        
        z1_threshold: float = np.percentile(
            np.abs(z1), 
            z1_threshold_percentile
        )
        
        if plot_mode == "absolute":
            z1_masked: np.ndarray = np.ma.masked_where(
                np.abs(z1) < z1_threshold, 
                np.abs(z1)
            )
            global_min1: float = 0.0
            global_max1: float = np.max(np.abs(z1))
            cmap_jet = plt.get_cmap("jet")
            jet_colors = cmap_jet(np.arange(cmap_jet.N))
            jet_colors[:, 3] = np.full(cmap_jet.N, 1.0)
            z1_cmap = ListedColormap(
                name="absolute_cmap", 
                colors=jet_colors
            )
        
        else:   # plot_mode == "normal"
            z1_masked: np.ndarray = np.ma.masked_where(
                np.abs(z1) < z1_threshold, 
                z1
            )
            global_min1: float = -np.max(np.abs(z1))
            global_max1: float = np.max(np.abs(z1))
            z1_cmap = LinearSegmentedColormap.from_list(
                name="normal_cmap", 
                colors=[
                    (0.0, (0.0, 0.0, 1.0, 1.0)), 
                    (0.4, (0.2, 0.2, 1.0, 0.8)),
                    (0.5, (1.0, 1.0, 1.0, 0.0)), 
                    (0.6, (1.0, 0.2, 0.2, 0.8)),
                    (1.0, (1.0, 0.0, 0.0, 1.0))
                ]
            )
        
        global_min0: float = np.min(z0)
        global_max0: float = np.max(z0)
        
        cbar_formattter = PrecisionScalarFormatter(precision=1, useMathText=True)
        cbar_formattter.set_scientific(True)
        cbar_formattter.set_powerlimits((-2, 2))

        if is_single_channel:
            fig, ax = plt.subplots(
                figsize=fig_size, 
                constrained_layout=True
            )

            ax.pcolormesh(
                x, 
                y, 
                z0, 
                shading="auto", 
                cmap="Greys", 
                alpha=0.8
            )

            im2 = ax.pcolormesh(
                x,
                y, 
                z1_masked, 
                shading="auto", 
                cmap=z1_cmap, 
                vmin=global_min1, 
                vmax=global_max1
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

            cbar = fig.colorbar(im2, ax=ax)
            cbar.ax.yaxis.set_major_formatter(cbar_formattter)
            cbar.ax.yaxis.get_offset_text().set_fontsize(tick_fontsize)
            cbar.ax.tick_params(
                labelsize=tick_fontsize,
                length=tick_length_major, 
                width=tick_width_major,
                direction="out"
            )
            if z1_colorbar_label is not None:
                cbar.set_label(z1_colorbar_label, fontsize=label_fontsize)
        
        else:
            n_channels: int = z0.shape[0]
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
                    
                    ax.pcolormesh(
                        x, 
                        y, 
                        z0[channel_idx], 
                        shading="auto", 
                        cmap="Greys", 
                        alpha=0.8, 
                        vmin=global_min0, 
                        vmax=global_max0
                    )

                    im2 = ax.pcolormesh(
                        x,
                        y, 
                        z1_masked[channel_idx], 
                        shading="auto", 
                        cmap=z1_cmap, 
                        vmin=global_min1, 
                        vmax=global_max1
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
            
            cbar = fig.colorbar(im2, ax=axes)
            cbar.ax.yaxis.set_major_formatter(cbar_formattter)
            cbar.ax.yaxis.get_offset_text().set_fontsize(tick_fontsize)
            cbar.ax.tick_params(
                labelsize=tick_fontsize,
                length=tick_length_major, 
                width=tick_width_major,
                direction="out"
            )
            if z1_colorbar_label is not None:
                cbar.set_label(z1_colorbar_label, fontsize=label_fontsize)
        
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
        
        
    def plot_global(
        self, 
        x: np.ndarray, 
        y: np.ndarray, 
        z: np.ndarray, 
        save_path: str, 
        fig_size: tuple[int, int] = (4, 3), 
        fig_format: str = "png", 
        fig_dpi: int = 300, 
        fig_pad_inches: float = 0.04, 
        plot_mode: str = "mean", 
        z_threshold_percentile: float | None = None, 
        n_cols: int | None = None, 
        channel_titles: list[str] | None = None, 
        x_label: str | None = None, 
        y_label: str | None = None, 
        z_colorbar_label: str | None = None, 
        fig_title: str | None = None
    ) -> None:
        """
        Plot Global IG attributions.

        Args:
            x (np.ndarray): X-axis values for the heatmap.
            y (np.ndarray): Y-axis values for the heatmap.
            z (np.ndarray): IG attribution values for the heatmap.
            save_path (str): Path to save the figure.
            fig_size (tuple[int, int]): Size of the figure. Defaults to (4, 3).
            fig_format (str, optional): Format of the saved figure. Defaults to "png".
            fig_dpi (int, optional): Dots per inch for the saved figure. Defaults to 300.
            fig_pad_inches (float, optional): Padding around the figure when saving. Defaults to 0.04.
            plot_mode (str, optional): Plot mode, either "mean" or "std". Defaults to "mean".
            z_threshold_percentile (float | None, optional): Threshold percentile for masking values in z. Defaults to None.
            n_cols (int | None, optional): Number of columns for subplots if z is multi-channel. Defaults to None.
            channel_titles (list[str] | None, optional): Titles for each channel subplot if z is multi-channel. Defaults to None.
            x_label (str | None, optional): Label for the x-axis. Defaults to None.
            y_label (str | None, optional): Label for the y-axis. Defaults to None.
            z_colorbar_label (str | None, optional): Label for the colorbar. Defaults to None.
            fig_title (str | None, optional): Title of the figure. Defaults to None.
        """
        
        if x.ndim != 1:
            raise ValueError("Input array x must be 1-dimensional.")

        if y.ndim != 1:
            raise ValueError("Input array y must be 1-dimensional.")

        if fig_size[0] <= 0 or fig_size[1] <= 0:
            raise ValueError("Figure size dimensions must be positive.")

        if z.ndim == 2:
            is_single_channel: bool = True

        elif z.ndim == 3:
            is_single_channel: bool = False

            if n_cols is None:
                raise ValueError(
                    "Number of columns must be specified for multi-channel data."
                )

            if n_cols <= 0:
                raise ValueError(
                    "Number of columns must be a positive integer."
                )

            if channel_titles is None:
                raise ValueError(
                    "Channel titles must be specified for multi-channel data."
                )

            if z.shape[0] != len(channel_titles):
                raise ValueError(
                    "Length of channel_titles must match number of channels in z."
                )

        else:
            raise ValueError(
                "Input array z must be 2-dimensional or 3-dimensional."
            )
        
        if plot_mode not in ["mean", "std"]:
            raise ValueError(
                "plot_mode must be one of 'mean' or 'std'."
            )
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        title_fontsize: int = 11
        label_fontsize: int = 10
        tick_fontsize: int = 9
        tick_length_major: float = 6.0
        tick_width_major: float = 1.2
        tick_length_minor: float = 4.0
        tick_width_minor: float = 0.8
        
        if z_threshold_percentile is None:
            z_threshold_percentile: float = 0.0
        
        if plot_mode == "mean":
            z_threshold: float = np.percentile(
                np.abs(z), 
                z_threshold_percentile
            )
            z_masked: np.ndarray = np.ma.masked_where(
                np.abs(z) < z_threshold, 
                z
            )
            global_min: float = - np.max(np.abs(z))
            global_max: float = np.max(np.abs(z))
            z_cmap = LinearSegmentedColormap.from_list(
                name="mean_cmap", 
                colors=[
                    (0.0, (0.0, 0.0, 1.0, 1.0)), 
                    (0.4, (0.2, 0.2, 1.0, 0.8)),
                    (0.5, (1.0, 1.0, 1.0, 0.0)), 
                    (0.6, (1.0, 0.2, 0.2, 0.8)),
                    (1.0, (1.0, 0.0, 0.0, 1.0))
                ]
            )
        
        else:   # plot_mode == "std"
            z_threshold: float = np.percentile(
                z, 
                z_threshold_percentile
            )
            z_masked: np.ndarray = np.ma.masked_where(
                z < z_threshold, 
                z
            )
            global_min: float = 0.0
            global_max: float = np.max(z)
            z_cmap = LinearSegmentedColormap.from_list(
                name="std_cmap", 
                colors=[
                    (0.0, (1.0, 1.0, 1.0, 0.0)), 
                    (0.2, (1.0, 0.8, 1.0, 0.8)),
                    (1.0, (1.0, 0.0, 1.0, 1.0))
                ]
            )
        
        cbar_formatter = PrecisionScalarFormatter(precision=1, useMathText=True)
        cbar_formatter.set_scientific(True)
        cbar_formatter.set_powerlimits((-2, 2))
        
        if is_single_channel:
            fig, ax = plt.subplots(
                figsize=fig_size, 
                constrained_layout=True
            )

            im = ax.pcolormesh(
                x,
                y, 
                z_masked, 
                shading="auto", 
                cmap=z_cmap, 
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
            
            if x_label is not None:
                ax.set_xlabel(x_label, fontsize=label_fontsize)
            if y_label is not None:
                ax.set_ylabel(y_label, fontsize=label_fontsize)

            cbar = fig.colorbar(im, ax=ax)
            cbar.ax.yaxis.set_major_formatter(cbar_formatter)
            cbar.ax.yaxis.get_offset_text().set_fontsize(tick_fontsize)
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
                        z_masked[channel_idx], 
                        shading="auto", 
                        cmap=z_cmap, 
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
                    
                    ax.set_title(
                        channel_titles[channel_idx], 
                        fontsize=label_fontsize
                    )
            
            cbar = fig.colorbar(im, ax=axes)
            cbar.ax.yaxis.set_major_formatter(cbar_formatter)
            cbar.ax.yaxis.get_offset_text().set_fontsize(tick_fontsize)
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
