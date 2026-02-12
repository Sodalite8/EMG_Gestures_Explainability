import os
import copy
import torch
import torch.nn as nn
from training.scorer import BaseScorer


class EarlyStopping:
    def __init__(
        self, 
        patience: int, 
        delta: float = 0.0, 
        mode: str = "min", 
        verbose: bool = False, 
        scorer: BaseScorer | None = None, 
        should_hold_best_model: bool = False, 
        best_model_path: str | None = None
    ):
        if delta < 0:
            raise ValueError("Delta must be Non-Negative.")
        
        if mode == "min":
            self.best_metric = float("inf")
            self.comparison_fn = lambda best, new: best > new
            self.delta: float = -delta
        elif mode == "max":
            self.best_metric = float("-inf")
            self.comparison_fn = lambda best, new: best < new
            self.delta: float = delta
        else:
            raise ValueError("Mode should be 'min' or 'max'")
        
        if best_model_path is not None:
            os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
        
        self.patience: int = patience
        self.mode: str = mode
        
        self.counter: int = 0
        self.early_stop: bool = False
        
        self.verbose: bool = verbose
        
        self.initial_scorer: BaseScorer | None = copy.deepcopy(scorer)
        self.best_scorer: BaseScorer | None = copy.deepcopy(scorer)
        self.is_initialized_best_scorer: bool = (scorer is not None)
        
        self.best_model_state: dict | None = None
        self.should_hold_best_model: bool = should_hold_best_model
        
        self.best_model_path: str | None = best_model_path
        self.should_save_best_model: bool = (best_model_path is not None)
    
    
    def step(
        self, 
        metric: float, 
        scorer: BaseScorer | None = None, 
        model: nn.Module | None = None
    ) -> bool:
        if self.comparison_fn(self.best_metric + self.delta, metric):
            _prev_best_metric: float = self.best_metric
            
            self.best_metric = metric
            if self.is_initialized_best_scorer:
                if scorer is None:
                    print("Warning: No Scorer Provided to Update Best Scorer.")
                    print("Best Scorer Not Updated.")
                else:
                    self.best_scorer = copy.deepcopy(scorer)
            else:
                if scorer is not None:
                    print("Warning: No Scorer was Provided at Initialization.")
                    print("Best Scorer Not Updated.")
            
            if self.should_hold_best_model:
                if model is None:
                    print("Warning: No Model Provided to Update Best Model State.")
                    print("Best Model State Not Updated.")
                else:
                    self.best_model_state = copy.deepcopy(
                        {key: value.cpu() for key, value in model.state_dict().items()}
                    )
            elif model is not None and not self.should_save_best_model:
                print("Warning: Holding Best Model State is Disabled and No File Path Provided for Saving.")
                print("Best Model State Not Updated.")
            self.counter = 0
            
            if self.verbose:
                print(f"Best Metric Improved: {_prev_best_metric:.4f} -> {self.best_metric:.4f}")
            
            self._save_best_model(model)
        
        else:
            self.counter += 1
            
            if self.verbose:
                print(f"No Best Metric Improvement: {metric:.4f} (Counter: {self.counter}/{self.patience})")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early Stopping Triggered.")
        
        return self.early_stop
    
    
    def reset(self) -> None:
        if self.mode == "min":
            self.best_metric = float("inf")
        else:
            self.best_metric = float("-inf")
        self.counter = 0
        self.early_stop = False
        self.best_scorer = copy.deepcopy(self.initial_scorer)
        self.best_model_state = None
    
    
    def get_counter(self) -> int:
        return self.counter
    
    
    def is_early_stop(self) -> bool:
        return self.early_stop
    
        
    def get_best_metric(self) -> float:
        return self.best_metric
    
    
    def get_best_scorer(self) -> BaseScorer | None:
        if self.best_scorer is None:
            print("No Best Scorer Saved Yet.")
            return None
        
        return self.best_scorer
    
    
    def get_best_model_state(self) -> dict | None:
        if self.best_model_state is None:
            print ("No Best Model Saved Yet.")
            return None
        
        return self.best_model_state
    
    
    def _save_best_model(self, model: nn.Module | None) -> None:
        if self.should_save_best_model:
            if model is None:
                print("Warning: No Model Provided to Save Best Model.")
                print("Best Model Not Saved.")
            elif self.best_model_path is not None:
                torch.save(model.state_dict(), self.best_model_path)
                
                if self.verbose:
                    print(f"Best Model Saved to {self.best_model_path} with Metric: {self.best_metric:.4f}")
