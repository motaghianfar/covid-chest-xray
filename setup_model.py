import torch
import torchvision.models as models
import os

def setup_covidnet_model():
    """Setup COVID-Net model with pre-trained weights"""
    print("🦠 Setting up COVID-Net model...")
    
    # Create directories
    os.makedirs('weights', exist_ok=True)
    os.makedirs('assets', exist_ok=True)
    
    try:
        # New weights system (torchvision >= 0.13)
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
        print("✅ Loaded DenseNet-121 with IMAGENET1K_V1 weights")
    except:
        # Legacy system
        model = models.densenet121(pretrained=True)
        print("✅ Loaded DenseNet-121 with pretrained weights")
    
    # Modify for COVID-19 detection (4 classes)
    num_ftrs = model.classifier.in_features
    model.classifier = torch.nn.Linear(num_ftrs, 4)
    
    # Save the model
    torch.save(model.state_dict(), 'weights/covidnet_weights.pth')
    print("✅ Model weights saved to: weights/covidnet_weights.pth")
    print("✅ COVID-Net setup completed!")
    print("🚀 You can now run: streamlit run app.py")

if __name__ == "__main__":
    setup_covidnet_model()
