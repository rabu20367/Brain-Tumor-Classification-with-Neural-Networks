#!/usr/bin/env python3
"""
Demo script for Brain Tumor Classification
"""

import numpy as np
from PIL import Image
import config
from models.attention_cnn import EfficientCNN
from models.transfer_learning import AdvancedXception

def create_demo_image():
    """Create a demo brain MRI image for testing"""
    # Create a random image that looks like a brain MRI
    image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Add some structure to make it look more like a brain
    center_x, center_y = 256, 256
    y, x = np.ogrid[:512, :512]
    
    # Create circular structure
    mask = (x - center_x)**2 + (y - center_y)**2 < 200**2
    image[mask] = np.random.randint(100, 200, (np.sum(mask), 3))
    
    return Image.fromarray(image)

def demo_models():
    """Demo the model architectures"""
    print("🧠 Brain Tumor Classification Demo")
    print("=" * 50)
    
    # Create demo image
    demo_image = create_demo_image()
    demo_image.save("demo_brain_mri.png")
    print("✅ Created demo brain MRI image: demo_brain_mri.png")
    
    # Demo Attention CNN
    print("\n🔬 Building Attention CNN...")
    attention_cnn = EfficientCNN()
    attention_model = attention_cnn.build_model()
    print(f"✅ Attention CNN built with {attention_model.count_params():,} parameters")
    
    # Demo Xception
    print("\n🔬 Building Xception model...")
    xception = AdvancedXception()
    xception_model, base_model = xception.build_model()
    print(f"✅ Xception model built with {xception_model.count_params():,} parameters")
    
    # Demo prediction
    print("\n🔮 Making predictions...")
    image_array = np.array(demo_image).astype(np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    
    # Attention CNN prediction
    attention_pred = attention_model.predict(image_array, verbose=0)[0]
    attention_class = config.CONFIG["class_names"][np.argmax(attention_pred)]
    attention_confidence = np.max(attention_pred)
    
    print(f"🎯 Attention CNN: {attention_class} ({attention_confidence:.2f})")
    
    # Xception prediction
    xception_pred = xception_model.predict(image_array, verbose=0)[0]
    xception_class = config.CONFIG["class_names"][np.argmax(xception_pred)]
    xception_confidence = np.max(xception_pred)
    
    print(f"🎯 Xception: {xception_class} ({xception_confidence:.2f})")
    
    print("\n✅ Demo completed successfully!")
    print("\nTo run the full Streamlit app:")
    print("streamlit run streamlit_app.py")

if __name__ == "__main__":
    demo_models()
