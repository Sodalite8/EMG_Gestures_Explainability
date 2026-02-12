import os
import torch
import common.constants as C
from models import CNNMLP


def main():
    device = torch.device("cpu")
    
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
    
    model_path: str = os.path.join(
        C.TRAINED_MODEL_DIR, 
        f"best_model.pth"
    )
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model file not found at: {model_path}"
        )
    
    print(f"Loading trained model from {model_path}...")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    for name, layer in model.named_modules():
        print(name, "->", layer.__class__.__name__)


if __name__ == "__main__":
    main()
