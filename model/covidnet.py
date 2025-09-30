import torch
import torch.nn as nn
import torchvision.models as models
import os
import numpy as np

class COVIDNetModel:
    def __init__(self, num_classes=4):
        self.model = None
        self.num_classes = num_classes
        self.weights_path = "weights/covidnet_weights.pth"
        
    def create_model(self):
        """Create COVID-Net model architecture"""
        # Using DenseNet-121 as base (similar to COVID-Net)
        try:
            # New torchvision weights system
            weights = models.DenseNet121_Weights.IMAGENET1K_V1
            base_model = models.densenet121(weights=weights)
        except:
            # Legacy system
            base_model = models.densenet121(pretrained=True)
        
        # Modify classifier for COVID-19 detection
        num_ftrs = base_model.classifier.in_features
        base_model.classifier = nn.Linear(num_ftrs, self.num_classes)
        
        return base_model
    
    def load_model(self, weights_path=None):
        """Load model with weights"""
        if weights_path:
            self.weights_path = weights_path
            
        self.model = self.create_model()
        
        # Load trained weights if available
        if os.path.exists(self.weights_path):
            try:
                checkpoint = torch.load(self.weights_path, map_location='cpu')
                if 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                print("✅ COVID-Net weights loaded successfully!")
            except Exception as e:
                print(f"⚠️ Could not load custom weights: {e}")
                print("✅ Using ImageNet pre-trained weights")
        else:
            print("✅ Using ImageNet pre-trained DenseNet-121 weights")
        
        self.model.eval()
        return self.model
    
    def predict(self, image_tensor):
        """Make prediction on processed image"""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            return probabilities.cpu().numpy()[0]
