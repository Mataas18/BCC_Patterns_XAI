"""
Utilities to build `torchvision` models with small modifications for BCC pattern
classification (binary and multi-label modes).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from utils import ChannelAttention, SpatialAttention, LayerNorm2d, normalize_config
import torchvision.transforms.v2 as transforms

class SimpleBinaryModel(nn.Module):
    def __init__(self,
                 config: dict,
                 fine_tuning: bool = False):
        """
        Initializes a `SimpleBinaryModel` using a `torchvision` backbone.

        Args:
            config (dict): Experiment/model configuration dictionary.
            fine_tuning (bool): If `True`, enables fine-tuning mode.

        """
        super(SimpleBinaryModel, self).__init__()
        config = normalize_config(config)

        self.basic_transforms = None
        self.is_vit = False  # Flag to identify ViT models
        
        # Load pretrained model
        if config['Model'] == 'MobileNetV2':
            weights = models.MobileNet_V2_Weights.DEFAULT
            self.model = models.mobilenet_v2(weights=weights)
        elif 'MobileNetV3' in config['Model']:
            if 'Large' in config['Model']:
                weights = models.MobileNet_V3_Large_Weights.DEFAULT
                self.model = models.mobilenet_v3_large(weights=weights)
            elif 'Small' in config['Model']:
                weights = models.MobileNet_V3_Small_Weights.DEFAULT
                self.model = models.mobilenet_v3_small(weights=weights)
        elif 'ConvNext' in config['Model']:
            if 'Tiny' in config['Model']:
                weights = models.ConvNeXt_Tiny_Weights.DEFAULT
                self.model = models.convnext_tiny(weights)
            elif 'Small' in config['Model']:
                weights = models.ConvNeXt_Small_Weights.DEFAULT
                self.model = models.convnext_small(weights) 
        elif 'ViT' in config['Model']:
            self.is_vit = True
            if 'B_32' in config['Model']:
                weights = models.ViT_B_32_Weights.DEFAULT
                self.model = models.vit_b_32(weights=weights)
            elif 'B_16' in config['Model']:
                weights = models.ViT_B_16_Weights.DEFAULT
                self.model = models.vit_b_16(weights=weights)
        
        # Get classifier input size depending on model type
        if self.is_vit:
            Classifier_size = self.model.heads.head.in_features  # ViT: heads.head is nn.Linear
        else:
            for layer in self.model.classifier:
                if isinstance(layer, nn.Linear):
                    Classifier_size = layer.in_features
                    break
        
        # Fine-tuning: unfreeze the last N blocks
        if fine_tuning or config['Trainable']:
            if config['Trainable_blocks'] == 'All':
                for param in self.model.parameters():
                    param.requires_grad = True
            else:
                for param in self.model.parameters():
                    param.requires_grad = False

                num_blocks = config['Trainable_blocks']
                
                if self.is_vit:
                    # ViT: unfreeze last N transformer encoder blocks
                    encoder_layers = list(self.model.encoder.layers.children())
                    if num_blocks > len(encoder_layers):
                        raise ValueError(
                            f"ViT has only {len(encoder_layers)} transformer blocks; cannot unfreeze {num_blocks}."
                        )
                    for layer in encoder_layers[-num_blocks:]:
                        for param in layer.parameters():
                            param.requires_grad = True
                elif hasattr(self.model, 'features'):
                    conv_layers = list(self.model.features.children())
                    if num_blocks > len(conv_layers):
                        raise ValueError(
                            f"The model has only {len(conv_layers)} convolutional blocks; cannot unfreeze {num_blocks}."
                        )
                    for layer in conv_layers[-num_blocks:]:
                        for param in layer.parameters():
                            param.requires_grad = True
                else:
                    raise ValueError("The model does not have a 'features' attribute.")
        else:
            for param in self.model.parameters():
                param.requires_grad = False
            
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten(1,3)
        
        dense_1 = config['Dense_units_1']
        dense_2 = config['Dense_units_2']
        
        # Build classifier based on model type
        if self.is_vit:
            # ViT uses heads.head
            if dense_1 != 0 and dense_2 == 0:
                self.model.heads.head = nn.Sequential(
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, 2)
                )
            elif dense_1 != 0 and dense_2 != 0:
                self.model.heads.head = nn.Sequential(
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, dense_2),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_2, 2)
                )
            elif dense_1 == 0 and dense_2 == 0:
                self.model.heads.head = nn.Sequential(
                    nn.Dropout(config['Dropout']),
                    nn.Linear(Classifier_size, 2)
                )
        else:
            # CNN models use classifier
            if 'ConvNext' in config['Model']:
                capas_convnext = nn.Sequential(
                    LayerNorm2d((Classifier_size,), eps=1e-06, elementwise_affine=True),
                    nn.Flatten(1)
                )
            
            if dense_1 != 0 and dense_2 == 0:
                self.model.classifier = nn.Sequential(
                    *(capas_convnext if 'ConvNext' in config['Model'] else [nn.Identity()]),
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, 2)
                )
            elif dense_1 != 0 and dense_2 != 0:
                self.model.classifier = nn.Sequential(
                    *(capas_convnext if 'ConvNext' in config['Model'] else [nn.Identity()]),
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, dense_2),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_2, 2)
                )
            elif dense_1 == 0 and dense_2 == 0:
                self.model.classifier = nn.Sequential(
                    *(capas_convnext if 'ConvNext' in config['Model'] else [nn.Identity()]),
                    nn.Dropout(config['Dropout']),
                    nn.Linear(Classifier_size, 2)
                )
            
        self.softmax = nn.Softmax(dim=1)
        
        self.basic_transforms = transforms.Compose([
                                                    transforms.ToImage(),
                                                    transforms.ToDtype(torch.float32, scale=True),
                                                    # transforms.Resize(weights.transforms().resize_size)
                                                    ])
        
    def forward(self, x):
        """
        Forward pass for `SimpleBinaryModel`.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.

        """
        
        if self.basic_transforms is not None:
            basic_transforms = self.basic_transforms
            x = basic_transforms(x)
            
        x = self.model(x)
        # x = self.softmax(x).squeeze()
        return x

    def get_size(self):
        """
        Computes the model size as the number of trainable parameters.

        Returns:
            int: Total number of trainable parameters.
        """
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params

    def list_layers(self):
        """
        Lists model layers and whether they are trainable.

        Returns:
            list: List of `(name, trainable)` tuples.
        """
        layers_info = []
        for name, param in self.named_parameters():
            layers_info.append((name, param.requires_grad))
        return layers_info
    
    def classifier_tuning(self, config: dict):
        """
        Rebuilds the classifier part of the model.
        
        Args:
            config (dict): Model configuration dictionary.
        """
        config = normalize_config(config)
        dense_1 = config['Dense_units_1']
        dense_2 = config['Dense_units_2']
        
        # Get classifier size depending on model type
        if self.is_vit:
            first_layer = self.model.heads.head
            if isinstance(first_layer, nn.Sequential):
                for layer in first_layer:
                    if isinstance(layer, nn.Linear):
                        Classifier_size = layer.in_features
                        break
            else:
                Classifier_size = first_layer.in_features
        else:
            for layer in self.model.classifier:
                if isinstance(layer, nn.Linear):
                    Classifier_size = layer.in_features
                    break
        
        # Rebuild classifier
        if self.is_vit:
            if dense_1 != 0 and dense_2 == 0:
                self.model.heads.head = nn.Sequential(
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, 2)
                )
            elif dense_1 != 0 and dense_2 != 0:
                self.model.heads.head = nn.Sequential(
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, dense_2),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_2, 2)
                )
            elif dense_1 == 0 and dense_2 == 0:
                self.model.heads.head = nn.Sequential(
                    nn.Dropout(config['Dropout']),
                    nn.Linear(Classifier_size, 2)
                )
        else:
            # ...existing CNN classifier code...
            if dense_1 != 0 and dense_2 == 0:
                self.model.classifier = nn.Sequential(
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, 2)
                )
            elif dense_1 != 0 and dense_2 != 0:
                self.model.classifier = nn.Sequential(
                    nn.Linear(Classifier_size, dense_1),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_1, dense_2),
                    nn.Dropout(config['Dropout']),
                    nn.ReLU(),
                    nn.Linear(dense_2, 2)
                )
            elif dense_1 == 0 and dense_2 == 0:
                self.model.classifier = nn.Sequential(
                    nn.Dropout(config['Dropout']),
                    nn.Linear(Classifier_size, 2)
                )
    
class SimpleBinaryModel_Attention(nn.Module):
    def __init__(self,
                 config: dict,
                 fine_tuning: bool = False):
        """
        Initializes a `SimpleBinaryModel_Attention` using a `torchvision` backbone.

        Args:
            config (dict): Experiment/model configuration dictionary.
            fine_tuning (bool): If `True`, enables fine-tuning mode.

        """
        super().__init__()
        config = normalize_config(config)

        # Load pretrained model
        if config['Model'] == 'MobileNetV2':
            weights = models.MobileNet_V2_Weights.DEFAULT
            self.model = models.mobilenet_v2(weights=weights)
        elif 'MobileNetV3' in config['Model']:
            if 'Large' in config['Model']:
                weights = models.MobileNet_V3_Large_Weights.DEFAULT
                self.model = models.mobilenet_v3_large(weights=weights)
            elif 'Small' in config['Model']:
                weights = models.MobileNet_V3_Small_Weights.DEFAULT
                self.model = models.mobilenet_v3_small(weights=weights)
        elif 'ConvNext' in config['Model']:
            if 'Base' in config['Model']:
                weights = models.ConvNeXt_Base_Weights.DEFAULT
                self.model = models.convnext_base(weights=weights)
            elif 'Tiny' in config['Model']:
                weights = models.ConvNeXt_Tiny_Weights.DEFAULT
                self.model = models.convnext_tiny(weights=weights)
            elif 'Small' in config['Model']:
                weights = models.ConvNeXt_Small_Weights.DEFAULT
                self.model = models.convnext_small(weights=weights) 
                
        self.basic_transforms = transforms.Compose([
                                                    transforms.ToImage(),
                                                    transforms.ToDtype(torch.float32, scale=True),
                                                    transforms.Resize(weights.transforms().resize_size)
                                                    ])
        
        Classifier_size = self.model.classifier[-1].in_features


        self.attention = config['Model']
        
        # Fine-tuning: unfreeze the last N blocks, or train the full model if requested
        if fine_tuning or config['Trainable']:
            #Unfreez -N layers
            if config['Trainable_blocks'] == 'All':
                for param in self.model.parameters():
                    param.requires_grad = True
            else:
                for param in self.model.features[-config['Trainable_blocks']:].parameters():
                    param.requires_grad = True
        else:
            for param in self.model.parameters():
                param.requires_grad = False
        
            
        self.spatial_attention = SpatialAttention(kernel_size=7)
        self.channel_attention = ChannelAttention(in_planes=Classifier_size, ratio=16)
        
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Add the Dense part of the architecture 
        dense_1 = config['Dense_units_1']
        dense_2 = config['Dense_units_2']


        ## If the model is a ConvNext, the classifier is different it needs a norm layer and a flatten layer
        if 'ConvNext' in config['Model']:
            capas_convnext = nn.Sequential(
                LayerNorm2d((Classifier_size,), eps=1e-06, elementwise_affine=True),
                nn.Flatten(1)
            )
        
        if dense_1 != 0 and dense_2 == 0:
            self.model.classifier = nn.Sequential(
                *(capas_convnext if 'ConvNext' in config['Model'] else [self.gap]),
                nn.Linear(Classifier_size, dense_1),
                nn.Dropout(config['Dropout']),
                nn.ReLU(),
                nn.Linear(dense_1, 2)
            )
            
        elif dense_1 != 0 and dense_2 != 0:
            self.model.classifier = nn.Sequential(
                *(capas_convnext if 'ConvNext' in config['Model'] else [self.gap]),
                nn.Linear(Classifier_size, dense_1),
                nn.Dropout(config['Dropout']),
                nn.ReLU(),
                nn.Linear(dense_1, dense_2),
                nn.Dropout(config['Dropout']),
                nn.ReLU(),
                nn.Linear(dense_2, 2)
            )
        elif dense_1 == 0 and dense_2 == 0:
            self.model.classifier = nn.Sequential(
                *(capas_convnext if 'ConvNext' in config['Model'] else [self.gap]),
                nn.Dropout(config['Dropout']),
                nn.Linear(Classifier_size, 2)
            )
            
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.

        """
        
        # spatial_features = self.spatial_attention(x) * x
        # fused_features = spatial_features + channel_features
        
        if self.basic_transforms is not None:
            basic_transforms = self.basic_transforms
            x = basic_transforms(x)        
        
        
        x = self.model.features(x)
        if 'Channel' in self.attention:
            x = self.channel_attention(x) * self.gap(x)
        # elif 'Attention' in self.attention:
        #     attention_features = (self.channel_attention(x) * x) * self.spatial_attention(x)
        #     x = self.gap(attention_features)
        x = self.model.classifier(x) if 'ConvNext' == self.model.__class__.__name__ else self.model.classifier(x)
        
        return x
