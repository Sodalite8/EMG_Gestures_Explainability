import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        first_stride: int = 1, 
        downsample: nn.Module | None = None
    ):
        super().__init__()
        
        self.conv1 = nn.Conv2d(
            in_channels=in_channels, 
            out_channels=out_channels, 
            kernel_size=3, 
            stride=first_stride, 
            padding=1, 
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        # <- Activation
        
        self.conv2 = nn.Conv2d(
            in_channels=out_channels, 
            out_channels=out_channels, 
            kernel_size=3, 
            stride=1, 
            padding=1, 
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = downsample
        
        # <- Activation
    
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z: torch.Tensor = self.conv1(x)
        z = self.bn1(z)
        z = F.silu(z)
        
        z = self.conv2(z)
        z = self.bn2(z)
        
        if self.downsample is not None:
            x = self.downsample(x)
        
        z = z + x
        z = F.silu(z)
        
        return z


class EncoderCNN(nn.Module):
    def __init__(
        self, 
        in_channels: int, 
        layer1_out_channels: int, 
        layer2_block_num: int, 
        layer2_out_channels: int, 
        layer3_block_num: int, 
        layer3_out_channels: int, 
        final_layer_pool_size: tuple[int, int]
    ):
        super().__init__()
        
        self.conv_layer1 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels, 
                out_channels=layer1_out_channels, 
                kernel_size=7, 
                stride=2, 
                padding=3, 
                bias=False
            ), 
            nn.BatchNorm2d(layer1_out_channels), 
            nn.SiLU(), 
            nn.MaxPool2d(
                kernel_size=3, 
                stride=2, 
                padding=1
            )
        )
        
        self.conv_layer2 = self._make_single_layer(
            block_num=layer2_block_num, 
            in_channels=layer1_out_channels, 
            out_channels=layer2_out_channels, 
            first_stride=1
        )
        self.conv_layer3 = self._make_single_layer(
            block_num=layer3_block_num, 
            in_channels=layer2_out_channels, 
            out_channels=layer3_out_channels, 
            first_stride=2
        )
        
        self.final_layer = nn.Sequential(
            nn.AdaptiveAvgPool2d(final_layer_pool_size), 
            nn.Flatten()
        )
        
        self.out_channels: int = layer3_out_channels \
            * final_layer_pool_size[0] * final_layer_pool_size[1]
    
    
    def _make_single_layer(
        self, 
        block_num: int, 
        in_channels: int, 
        out_channels: int, 
        first_stride: int
    ) -> nn.Sequential:
        if in_channels == out_channels and first_stride == 1:
            downsample = None
        else:
            downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels, 
                    out_channels=out_channels, 
                    kernel_size=1, 
                    stride=first_stride, 
                    bias=False
                ), 
                nn.BatchNorm2d(out_channels)
            )
        
        blocks: list[nn.Module] = []
        
        blocks.append(BasicBlock(
            in_channels=in_channels, 
            out_channels=out_channels, 
            first_stride=first_stride, 
            downsample=downsample
        ))
        
        for _ in range(1, block_num):
            blocks.append(BasicBlock(
                in_channels=out_channels, 
                out_channels=out_channels,
                first_stride=1,
                downsample=None
            ))
        
        return nn.Sequential(*blocks)
    
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z: torch.Tensor = self.conv_layer1(x)
        z = self.conv_layer2(z)
        z = self.conv_layer3(z)
        z = self.final_layer(z)
        
        return z


class DecoderMLP(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int, 
        output_dim: int, 
        dropout: float
    ):
        super().__init__()
        
        self.mlp_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), 
            nn.SiLU(), 
            nn.Dropout(dropout), 
            nn.Linear(hidden_dim, output_dim)
        )
    
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z: torch.Tensor = self.mlp_layers(x)
        
        return z
