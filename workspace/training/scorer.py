import os
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix
)


class BaseScorer:
    def __init__(self):
        self.scores: dict[str, float] = {}
    
    
    def update_scores(self) -> None:
        pass
    
    
    def get_score(self, score_name: str) -> float:
        if score_name in self.scores.keys():
            return self.scores[score_name]
        else:
            raise ValueError(f"Score '{score_name}' not found in scores.")
    
    
    def get_all_scores(self) -> dict[str, float]:
        return self.scores
    
    
    def save_all_scores(self, save_path: str) -> None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        try:
            with open(save_path, "w", encoding="utf-8") as f:
                yaml.dump(
                    self.scores, 
                    f, 
                    sort_keys=False, 
                    allow_unicode=True, 
                    indent=4
                )
            print(f"Scores saved to {save_path}")
        
        except Exception as e:
            print(f"Error saving scores to {save_path}: {e}")


class ClassificationScorer(BaseScorer):
    def __init__(self):
        super().__init__()
        self.confusion_matrix: np.ndarray | None = None
    
    
    def update_scores(
        self, 
        loss: float, 
        y_true: torch.Tensor, 
        y_pred: torch.Tensor
    ) -> None:
        y_true_cpu = y_true.cpu()
        y_pred_cpu = y_pred.cpu()
        
        if y_pred_cpu.dim() > 1:
            y_pred_cpu = torch.argmax(y_pred_cpu, dim=1)
        
        self.scores["loss"] = loss
        self.scores["accuracy"] = accuracy_score(
            y_true=y_true_cpu, 
            y_pred=y_pred_cpu
        )
        self.scores["precision"] = precision_score(
            y_true=y_true_cpu, 
            y_pred=y_pred_cpu, 
            average="weighted", 
            zero_division=0
        )
        self.scores["recall"] = recall_score(
            y_true=y_true_cpu, 
            y_pred=y_pred_cpu, 
            average="weighted", 
            zero_division=0
        )
        self.scores["f1_score"] = f1_score(
            y_true=y_true_cpu, 
            y_pred=y_pred_cpu, 
            average="weighted", 
            zero_division=0
        )
        
        self.confusion_matrix = confusion_matrix(
            y_true=y_true_cpu, 
            y_pred=y_pred_cpu
        )
    
    
    def save_confusion_matrix(self, save_path: str) -> None:
        if self.confusion_matrix is None:
            print("Confusion matrix is not available.")
            return
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        try:
            np.save(
                save_path, 
                self.confusion_matrix, 
                allow_pickle=False
            )
        
        except Exception as e:
            print(f"Error saving confusion matrix to {save_path}: {e}")
    
    
    def plot_confusion_matrix(
        self, 
        save_path: str, 
        fig_size: tuple[int, int] = (4, 3), 
        fig_format: str = "png", 
        fig_dpi: int = 300, 
        fig_pad_inches: float = 0.04, 
        x_label: str | None = None, 
        y_label: str | None = None, 
        x_ticklabels: list[str] | None = None, 
        y_ticklabels: list[str] | None = None, 
        figtitle: str | None = None
    ) -> None:
        if self.confusion_matrix is None:
            print("Confusion matrix is not available.")
            return
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        title_fontsize: int = 20
        label_fontsize: int = 18
        tick_fontsize: int = 16
        
        fig, ax = plt.subplots(figsize=fig_size)
        
        sns.heatmap(
            self.confusion_matrix, 
            annot=True, 
            fmt="d", 
            cmap="Blues", 
            cbar=False, 
            ax=ax, 
            annot_kws={
                "fontsize": tick_fontsize
            }
        )
        
        ax.xaxis.set_label_position('top')
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.tick_top()
        
        if x_label is not None:
            ax.set_xlabel(x_label, fontsize=label_fontsize)
        if y_label is not None:
            ax.set_ylabel(y_label, fontsize=label_fontsize)
        
        if x_ticklabels is not None:
            ax.set_xticklabels(
                x_ticklabels, 
                fontsize=tick_fontsize
            )
        if y_ticklabels is not None:
            ax.set_yticklabels(
                y_ticklabels, 
                fontsize=tick_fontsize
            )
        
        ax.tick_params(left=False, top=False)
        
        if figtitle is not None:
            fig.suptitle(figtitle, fontsize=title_fontsize)
        
        try:
            plt.tight_layout()
            fig.savefig(
                save_path, 
                format=fig_format, 
                dpi=fig_dpi, 
                bbox_inches="tight", 
                pad_inches=fig_pad_inches
            )
            plt.close(fig)
        
        except Exception as e:
            print(f"Error plotting confusion matrix to {save_path}: {e}")
