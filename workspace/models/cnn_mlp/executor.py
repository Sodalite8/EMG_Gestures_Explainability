import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from training import BaseScorer


class ExecutorCNNMLP():
    def __init__(
        self, 
        model: nn.Module, 
        optimizer: torch.optim.Optimizer, 
        loss_fn: nn.Module, 
        scorer: BaseScorer, 
        device: torch.device
    ):
        
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.scorer = scorer
        self.device = device
    
    
    def train_one_epoch(
        self, 
        dataloader: DataLoader
    ) -> float:
        
        total_loss: float = 0.0
        
        pbar = tqdm(
            enumerate(dataloader), 
            total=len(dataloader), 
            desc="Train"
        )
        
        self.model.train()
        for _, (x, y, _, _, _, _) in pbar:
            x: torch.Tensor = x.to(self.device)
            y: torch.Tensor = y.to(self.device)
            
            y_pred: torch.Tensor = self.model(x)
            
            loss: torch.Tensor = self.loss_fn(y_pred, y)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            pbar.set_postfix({
                "Batch Loss": f"{loss.item():.4f}"
            })
        
        average_loss: float = total_loss / len(dataloader)
        
        return average_loss
    
    
    def valid_one_epoch(
        self, 
        dataloader: DataLoader
    ) -> BaseScorer:
        
        total_loss: float = 0.0
        all_y_list: list[torch.Tensor] = []
        all_y_pred_list: list[torch.Tensor] = []
        
        pbar = tqdm(
            enumerate(dataloader), 
            total=len(dataloader), 
            desc="Valid"
        )
        
        self.model.eval()
        with torch.no_grad():
            for _, (x, y, _, _, _, _) in pbar:
                x: torch.Tensor = x.to(self.device)
                y: torch.Tensor = y.to(self.device)
                
                y_pred: torch.Tensor = self.model(x)
                
                loss: torch.Tensor = self.loss_fn(y_pred, y)
                
                total_loss += loss.item()
                
                all_y_list.append(y.detach().cpu())
                all_y_pred_list.append(y_pred.argmax(dim=1).detach().cpu())
                
                pbar.set_postfix({
                    "Batch Loss": f"{loss.item():.4f}"
                })
        
        average_loss: float = total_loss / len(dataloader)
        
        all_y: torch.Tensor = torch.cat(all_y_list, dim=0)
        all_y_pred: torch.Tensor = torch.cat(all_y_pred_list, dim=0)
        
        self.scorer.update_scores(
            loss=average_loss, 
            y_true=all_y, 
            y_pred=all_y_pred
        )
        
        return self.scorer
