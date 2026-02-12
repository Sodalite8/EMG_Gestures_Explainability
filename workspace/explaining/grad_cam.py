import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import LayerGradCam


class GradCAMExplainer():
    def __init__(
        self, 
        model: nn.Module, 
        device: torch.device
    ):
        """
        Class for explaining model predictions using Grad-CAM.

        Args:
            model (nn.Module): Neural network model to explain.
            device (torch.device): Device on which computations will be performed.
        """
        
        self.model = model.to(device)
        self.device = device
    
    
    def explain(
        self, 
        input_data: torch.Tensor, 
        true_label: int, 
        target_layer: nn.Module
    ) -> torch.Tensor:
        """
        Compute Grad-CAM of input_data about true_label 
        by focusing on target_layer.

        Args:
            input_data (torch.Tensor): Input data to to explain model estimations.
                (Channel, Frequency, Time) or (Batch, Channel, Frequency, Time)
            true_label (int): True label index of the input data.
            target_layer (nn.Module): Target layer to compute Grad-CAM.

        Returns:
            torch.Tensor: Grad-CAM attributions.
                (Batch, Frequency, Time)
        """
        
        if input_data.ndim == 3:
            input_data_batch: torch.Tensor = input_data.unsqueeze(0)
        elif input_data.ndim == 4:
            input_data_batch = input_data
        else:
            raise ValueError(
                "Input data must be a 3-dimensional or 4-dimensional tensor."
            )
        
        # Move input data tensors to device
        input_data_batch = input_data_batch.to(self.device)
        input_data_batch.requires_grad = True
        
        self.model.eval()
        
        # Initialize LayerGradCam
        layer_gc = LayerGradCam(self.model, target_layer)
        
        # Compute attributions
        attr: torch.Tensor = layer_gc.attribute(
            inputs=input_data_batch, 
            target=true_label
        )
        
        # Apply ReLU to the attributions
        attr = F.relu(attr)
        
        # Interpolate attributions to match size of input data
        attr = LayerGradCam.interpolate(
            layer_attribution=attr, 
            interpolate_dims=input_data_batch.shape[2:], 
            interpolate_mode="bilinear"
        )
        
        # Remove channel dimension
        attr = attr.squeeze(1)
        
        return attr
    
    
    def plot(
        self, 
        x: np.ndarray, 
        y: np.ndarray, 
        z: np.ndarray, 
        save_path: str, 
        fig_size: tuple[int, int] = (4, 3),
        fig_format: str = "png", 
        fig_dpi: int = 300, 
        fig_pad_inches: float = 0.04, 
        z_threshold_percentile: float | None = None, 
        x_label: str | None = None, 
        y_label: str | None = None, 
        z_colorbar_label: str | None = None,
        fig_title: str | None = None
    ) -> None:
        """
        Plot Grad-CAM attributions as heatmap.

        Args:
            x (np.ndarray): X-axis values for the heatmap.
            y (np.ndarray): Y-axis values for the heatmap.
            z (np.ndarray): Grad-CAM attribution values for the heatmap.
            save_path (str): Path to save the figure.
            fig_size (tuple[int, int]): Size of the figure. Defaults to (4, 3).
            fig_dpi (int, optional): Dots per inch for the saved figure. Defaults to 300.
            fig_pad_inches (float, optional): Padding around the figure when saving. Defaults to 0.04.
            fig_format (str, optional): Format of the saved figure. Defaults to "png".
            z_threshold_percentile (float | None, optional): Threshold percentile for masking values in z. Defaults to None.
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

        if z.ndim != 2:
            raise ValueError(
                "Input array z must be 2-dimensional."
            )
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        title_fontsize: int = 11 * 2
        label_fontsize: int = 10 * 2
        tick_fontsize: int = 9 * 2
        tick_length_major: float = 6.0 * 2
        tick_width_major: float = 1.2 * 2
        tick_length_minor: float = 4.0 * 2
        tick_width_minor: float = 0.8 * 2
        
        z_normalized = z / (np.max(z) + 1e-10)
        
        if z_threshold_percentile is None:
            z_threshold_percentile = 0.0
        
        z_threshold: float = np.percentile(
            z_normalized, 
            z_threshold_percentile
        )
        
        z_masked: np.ndarray = np.ma.masked_where(
            z_normalized < z_threshold, 
            z_normalized
        )

        fig, ax = plt.subplots(
            figsize=fig_size, 
            constrained_layout=True
        )

        im = ax.pcolormesh(
            x,
            y, 
            z_masked, 
            shading="auto", 
            cmap="jet",
            vmin=0.0, 
            vmax=1.0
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
