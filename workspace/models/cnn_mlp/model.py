import torch
import torch.nn as nn
from models.cnn_mlp.parts import EncoderCNN, DecoderMLP


class ModelCNNMLP(nn.Module):
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        encoder_cnn_layer1_out_channels: int, 
        encoder_cnn_layer2_block_num: int, 
        encoder_cnn_layer2_out_channels: int, 
        encoder_cnn_layer3_block_num: int, 
        encoder_cnn_layer3_out_channels: int, 
        encoder_cnn_final_layer_pool_size: tuple[int, int], 
        decoder_mlp_hidden_dim: int, 
        decoder_mlp_dropout: float
    ):
        super().__init__()
        
        self.encoder = EncoderCNN(
            in_channels=in_channels, 
            layer1_out_channels=encoder_cnn_layer1_out_channels, 
            layer2_block_num=encoder_cnn_layer2_block_num, 
            layer2_out_channels=encoder_cnn_layer2_out_channels, 
            layer3_block_num=encoder_cnn_layer3_block_num, 
            layer3_out_channels=encoder_cnn_layer3_out_channels, 
            final_layer_pool_size=encoder_cnn_final_layer_pool_size
        )
        self.decoder = DecoderMLP(
            input_dim=self.encoder.out_channels, 
            hidden_dim=decoder_mlp_hidden_dim, 
            output_dim=out_channels, 
            dropout=decoder_mlp_dropout
        )
        
        self.apply(self._init_weights)
    
    
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z: torch.Tensor = self.encoder(x)
        
        return self.decoder(z)
