"""
model.py - Neural network architecture definition.

This module defines the DR detection model architecture.
Supports various backbones with a custom classification head.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class DRModel(nn.Module):
    """Diabetic Retinopathy Classification Model."""
    
    def __init__(self, backbone='resnet50', num_classes=5, pretrained=True):
        """
        Args:
            backbone (str): Name of backbone architecture
            num_classes (int): Number of output classes
            pretrained (bool): Use pretrained weights
        """
        super(DRModel, self).__init__()
        
        self.backbone_name = backbone
        self.num_classes = num_classes
        
        # Load backbone
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove original FC layer
            
        elif backbone == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            
        elif backbone == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()

        elif backbone == 'efficientnet_b3':
            self.backbone = models.efficientnet_b3(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        elif backbone == 'efficientnet_b4':
            self.backbone = models.efficientnet_b4(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x (Tensor): Input images [batch_size, 3, H, W]
            
        Returns:
            logits (Tensor): Class logits [batch_size, num_classes]
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


def create_model(backbone='resnet50', num_classes=5, pretrained=True, device='cuda'):
    """
    Factory function to create and initialize model.
    
    Args:
        backbone (str): Backbone architecture name
        num_classes (int): Number of output classes
        pretrained (bool): Use pretrained weights
        device (str): Device to place model on
        
    Returns:
        model: Initialized PyTorch model
    """
    model = DRModel(
        backbone=backbone,
        num_classes=num_classes,
        pretrained=pretrained
    )
    
    model = model.to(device)
    return model


if __name__ == '__main__':
    # Test model creation
    print("Testing model creation...")
    
    # Create model
    model = create_model(backbone='resnet50', device='cpu')
    print(f"Model created: {model.backbone_name}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
