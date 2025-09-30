from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import cv2

def process_covid_image(image):
    """Preprocess image for COVID-Net"""
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    image = image.convert('RGB')
    return transform(image).unsqueeze(0)

def get_covid_labels():
    """Return COVID-Net class labels"""
    return ['COVID-19', 'Normal', 'Viral Pneumonia', 'Bacterial Pneumonia']

def enhance_xray_image(image):
    """Enhance X-ray image for better visualization"""
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Apply CLAHE for contrast enhancement
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(image)
    
    return Image.fromarray(enhanced)
