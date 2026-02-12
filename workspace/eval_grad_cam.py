import os
import numpy as np
import torch
import common.constants as C
from common.signal_utils import cwt_freq
from common.reproducibility import set_seeds
from training import EMGGestureDataset
from models import CNNMLP
from explaining import GradCAMExplainer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"==== Grad-CAM Evaluation ====")
    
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
    
    # Initialize Grad-CAM explainer
    grad_cam_explainer = GradCAMExplainer(
        model=model, 
        device=device
    )
    
    # Evaluate each data sample in the target dataset
    for target_data in target_dataset:
        # (Channel, Frequency, Time)
        input_data: torch.Tensor = target_data[0].to(device)
        true_label: int = target_data[1].item()
        count: int = target_data[2].item()
        subject_id: int = target_data[3].item()
        segment_id: int = target_data[4].item()
        interval_index: np.ndarray = target_data[5].numpy()
        
        print(f"==== Subject {subject_id} - Segment {segment_id} ====")
        
        print(f"Calculating Grad-CAM attributions...")
        
        set_seeds(0)
        
        # Compute Grad-CAM attributions
        # (Batch, Frequency, Time)
        attr: torch.Tensor = grad_cam_explainer.explain(
            input_data=input_data, 
            true_label=true_label, 
            target_layer=model.encoder.conv_layer3[-1].conv2
        )
        
        # Remove batch dimension
        # (Frequency, Time)
        attr = attr.squeeze(0)
        
        # Convert attributions to numpy array for plotting
        attr_array: np.ndarray = attr.detach().cpu().numpy()
        
        save_path: str = os.path.join(
            C.FIGURE_DIR_GRAD_CAM, 
            f"S{subject_id}_{C.TARGET_LABEL_NAMES_SMALL[true_label]}_C{count}_grad_cam.png"
        )
        
        print(f"Plotting Grad-CAM attributions to {save_path}...")
        
        t: np.ndarray = np.linspace(
            0, 
            (interval_index[1] - interval_index[0]) / C.FS, 
            input_data.shape[2]
        )
        
        f: np.ndarray = cwt_freq(
            f_min=C.EMG_CWT_F_MIN, 
            f_max=C.EMG_CWT_F_MAX, 
            f_num=C.EMG_CWT_F_NUM, 
            use_log_scale=True
        )
        
        # Plot attributions
        grad_cam_explainer.plot(
            x=t, 
            y=f, 
            z=attr_array, 
            save_path=save_path, 
            fig_size=(5.8, 4), 
            fig_pad_inches=0.04, 
            x_label="Time (s)", 
            y_label="Frequency (Hz)", 
            z_colorbar_label="Grad-CAM Attribution\n(Normalized)"
        )


if __name__ == "__main__":
    main()
