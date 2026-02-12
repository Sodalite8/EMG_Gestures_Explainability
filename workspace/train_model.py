import os
import textwrap
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import common.constants as C
from common.reproducibility import (
    set_seeds, 
    set_seeds_on_worker
)
from training import (
    EMGGestureDataset, 
    ClassificationScorer, 
    EarlyStopping
)
from models import CNNMLP, CNNMLPExecutor


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    
    set_seeds(0)
    
    train_dataset = EMGGestureDataset(
        input_dir=C.PROCESSED_DATA_DIR3,
        target_subject_ids=C.TRAIN_SUBJECT_IDS
    )
    test_dataset = EMGGestureDataset(
        input_dir=C.PROCESSED_DATA_DIR3,
        target_subject_ids=C.TEST_SUBJECT_IDS
    )
    
    train_dataloader = DataLoader(
        dataset=train_dataset, 
        batch_size=C.BATCH_SIZE, 
        shuffle=True, 
        num_workers=2, 
        pin_memory=True, 
        worker_init_fn=set_seeds_on_worker, 
        generator=torch.Generator().manual_seed(0)
    )
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=C.BATCH_SIZE, 
        shuffle=False, 
        num_workers=2, 
        pin_memory=True, 
        worker_init_fn=set_seeds_on_worker, 
        generator=torch.Generator().manual_seed(1)
    )
    
    set_seeds(10)
    
    model = CNNMLP(
        in_channels=len(C.TARGET_EMG_CHANNEL_IDS), 
        out_channels=len(C.TARGET_LABEL_IDS), 
        encoder_cnn_layer1_out_channels=C.ENCODER_CNN_LAYER1_OUT_CHANNELS, 
        encoder_cnn_layer2_block_num=C.ENCODER_CNN_LAYER2_BLOCK_NUM, 
        encoder_cnn_layer2_out_channels=C.ENCODER_CNN_LAYER2_OUT_CHANNELS, 
        encoder_cnn_layer3_block_num=C.ENCODER_CNN_LAYER3_BLOCK_NUM, 
        encoder_cnn_layer3_out_channels=C.ENCODER_CNN_LAYER3_OUT_CHANNELS, 
        encoder_cnn_final_layer_pool_size=C.ENCODER_CNN_FINAL_LAYER_POOL_SIZE, 
        decoder_mlp_hidden_dim=C.DECODER_MLP_HIDDEN_DIM, 
        decoder_mlp_dropout=C.DECODER_MLP_DROPOUT
    ).to(device)
    
    optimizer = torch.optim.Adam(
        params=model.parameters(), 
        lr=C.LR, 
        weight_decay=C.DECAY
    )
    
    loss_fn = nn.CrossEntropyLoss()
    
    scorer = ClassificationScorer()
    
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer=optimizer, 
        mode="max", 
        factor=C.SCHEDULER_FACTOR, 
        patience=C.SCHEDULER_PATIENCE
    )
    
    early_stopping = EarlyStopping(
        patience=C.PATIENCE, 
        mode="max", 
        verbose=True, 
        scorer=ClassificationScorer(), 
        should_hold_best_model=False, 
        best_model_path=os.path.join(C.TRAINED_MODEL_DIR, "best_model.pth")
    )
    
    executor = CNNMLPExecutor(
        model=model, 
        optimizer=optimizer, 
        loss_fn=loss_fn, 
        device=device, 
        scorer=scorer
    )
    
    set_seeds(20)
    
    for epoch in range(C.MAX_EPOCH):
        print(f"==== Epoch {epoch + 1}/{C.MAX_EPOCH} ====")
        
        train_loss: float = executor.train_one_epoch(train_dataloader)
        
        print(f"  Average Loss: {train_loss:.4f}")
        
        valid_scorer: ClassificationScorer = executor.valid_one_epoch(
            test_dataloader
        )
        
        valid_scores: dict[str, float] = valid_scorer.get_all_scores()
        valid_confusion_matrix: np.ndarray = valid_scorer.confusion_matrix
        
        print(f"  Average Loss: {valid_scores['loss']:.4f}")
        print(f"  Accuracy: {valid_scores['accuracy']:.4f}")
        print(f"  Precision: {valid_scores['precision']:.4f}")
        print(f"  Recall: {valid_scores['recall']:.4f}")
        print(f"  F1 Score: {valid_scores['f1_score']:.4f}")
        print(f"  Confusion Matrix:")
        formatted_str: str = f"{valid_confusion_matrix}"
        formatted_str: str = textwrap.indent(formatted_str, '    ')
        print(formatted_str)
        
        accuracy: float = valid_scores["accuracy"]
        
        lr_scheduler.step(accuracy)
        
        if early_stopping.step(accuracy, valid_scorer, model):
            break
    
    best_scorer: ClassificationScorer = early_stopping.get_best_scorer()
    best_scores: dict[str, float] = best_scorer.get_all_scores()
    best_confusion_matrix: np.ndarray = best_scorer.confusion_matrix
    
    print("==== Best Validation Scores ====")
    print(f"  Average Loss: {best_scores['loss']:.4f}")
    print(f"  Accuracy: {best_scores['accuracy']:.4f}")
    print(f"  Precision: {best_scores['precision']:.4f}")
    print(f"  Recall: {best_scores['recall']:.4f}")
    print(f"  F1 Score: {best_scores['f1_score']:.4f}")
    print(f"  Confusion Matrix:")
    formatted_str: str = f"{best_confusion_matrix}"
    formatted_str: str = textwrap.indent(formatted_str, '    ')
    print(formatted_str)
    
    save_path: str = os.path.join(
        C.TRAINED_MODEL_DIR, 
        "best_scores.yaml"
    )
    
    print(f"Saving the best scores to {save_path}...")
    
    best_scorer.save_all_scores(save_path)
    
    save_path: str = os.path.join(
        C.TRAINED_MODEL_DIR, 
        "best_confusion_matrix.npy"
    )
    
    print(f"Saving the best confusion matrix to {save_path}...")
    
    best_scorer.save_confusion_matrix(save_path)
    
    save_path: str = os.path.join(
        C.FIGURE_DIR_TRAINED_MODEL, 
        "best_confusion_matrix.png"
    )
    
    print(f"Plotting and saving the best confusion matrix to {save_path}...")
    
    best_scorer.plot_confusion_matrix(
        save_path=save_path, 
        fig_size=(8, 6),
        x_label="Predicted Label", 
        y_label="True Label", 
        x_ticklabels=C.TARGET_LABEL_NAMES, 
        y_ticklabels=C.TARGET_LABEL_NAMES
    )


if __name__ == "__main__":
    main()
