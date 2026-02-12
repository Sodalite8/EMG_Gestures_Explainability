import os
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader
import common.constants as C
from common.signal_utils import cwt_freq
from common.reproducibility import set_seeds, set_seeds_on_worker
from training import EMGGestureDataset
from models import CNNMLP
from explaining import IGExplainer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"==== Integrated Gradients Evaluation ====")
    
    # Load dataset only from the test subjects
    target_dataset = EMGGestureDataset(
        input_dir=C.PROCESSED_DATA_DIR3, 
        target_subject_ids=C.TEST_SUBJECT_IDS
    )
    
    model_path: str = os.path.join(
        C.TRAINED_MODEL_DIR, 
        f"best_model.pth"
    )
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model file not found at: {model_path}"
        )
    
    print(f"Loading trained model from {model_path}...")
    
    # Build trained model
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
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Initialize IG explainer
    # Default Number of Steps is 200
    ig_explainer = IGExplainer(
        model=model, 
        device=device
    )
    
    target_subsets: list[Subset] = []
    
    # Create subsets for each target label
    for target_label in range(len(C.TARGET_LABEL_IDS)):
        target_subset = Subset(
            target_dataset, 
            torch.where(target_dataset.labels == target_label)[0]
        )
        target_subsets.append(target_subset)
    
    # Evaluate each label
    for target_label, target_subset in enumerate(target_subsets):
        print(f"==== Label: {C.TARGET_LABEL_NAMES[target_label]} ====")
        
        target_dataloader = DataLoader(
            target_subset, 
            batch_size=4, 
            shuffle=False, 
            num_workers=2, 
            pin_memory=True, 
            worker_init_fn=set_seeds_on_worker, 
            generator=torch.Generator().manual_seed(0)
        )
        
        print(f"Calculating IG attributions for all samples...")
        
        # (Batch)(Sample, Channel, Frequency, Time)
        all_attr_list: list[np.ndarray] = []
        
        set_seeds(0)
        
        # Evaluate all samples in the subset by batch
        for (input_batch, label_batch, _, _, _, _) in target_dataloader:
            # (Sample, Channel, Frequency, Time)
            input_batch: torch.Tensor = input_batch.to(device)
            label: int = label_batch[0].item()
            
            # Compute IG attributions for the batch
            attr_batch: torch.Tensor = ig_explainer.explain(
                input_data=input_batch, 
                true_label=label, 
                baseline=torch.zeros_like(input_batch[0:1])
            )
            
            all_attr_list.append(attr_batch.detach().cpu().numpy())
        
        # Concatenate all attributions
        # (Sample, Channel, Frequency, Time)
        all_attr: np.ndarray = np.concatenate(all_attr_list, axis=0)
        
        # Compute mean and unbiased standard deviation across samples
        # (Channel, Frequency, Time)
        mean_attr: np.ndarray = np.mean(all_attr, axis=0)
        ustd_attr: np.ndarray = np.std(all_attr, axis=0, ddof=1)
        
        save_path: str = os.path.join(
            C.FIGURE_DIR_IG_GLOBAL, 
            f"{C.TARGET_LABEL_NAMES_SMALL[label]}_global_ig_mean.png"
        )
        
        print(f"Plotting mean of IG attributions to {save_path}...")
        
        t: np.ndarray = np.linspace(
            0, 
            1.0, 
            mean_attr.shape[2]
        )
        
        f: np.ndarray = cwt_freq(
            f_min=C.EMG_CWT_F_MIN, 
            f_max=C.EMG_CWT_F_MAX, 
            f_num=C.EMG_CWT_F_NUM, 
            use_log_scale=True
        )
        
        # Plot mean attributions
        ig_explainer.plot_global(
            x=t, 
            y=f, 
            z=mean_attr, 
            save_path=save_path, 
            plot_mode="mean", 
            z_threshold_percentile=95.0, 
            fig_size=(8.5, 2), 
            fig_pad_inches=0.02, 
            n_cols=4, 
            channel_titles=C.TARGET_EMG_CHANNEL_NAMES_SHORT, 
            x_label="Normalized Time", 
            y_label="Frequency (Hz)", 
            z_colorbar_label="IG Attribution\nMean"
        )
        
        save_path: str = os.path.join(
            C.FIGURE_DIR_IG_GLOBAL, 
            f"{C.TARGET_LABEL_NAMES_SMALL[label]}_global_ig_std.png"
        )
        
        print(f"Plotting root of unbiased variance of IG attributions to {save_path}...")
        
        # Plot root of unbiased variance of attributions
        ig_explainer.plot_global(
            x=t, 
            y=f, 
            z=ustd_attr, 
            save_path=save_path, 
            plot_mode="std", 
            z_threshold_percentile=95.0, 
            fig_size=(9.2, 2), 
            fig_pad_inches=0.02, 
            n_cols=4, 
            channel_titles=C.TARGET_EMG_CHANNEL_NAMES_SHORT, 
            x_label="Normalized Time", 
            y_label="Frequency (Hz)", 
            z_colorbar_label="IG Attribution\nRoot of\nUnbiased Variance"
        )


if __name__ == "__main__":
    main()
