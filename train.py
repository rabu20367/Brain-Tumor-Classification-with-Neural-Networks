#!/usr/bin/env python3
"""
Efficient Brain Tumor Classification Training Script
"""

import argparse
import os
from pathlib import Path
from data_pipeline import EfficientDataPipeline
from models.attention_cnn import EfficientCNN
from models.transfer_learning import AdvancedXception
from training import AdvancedTrainer
import config

def main():
    parser = argparse.ArgumentParser(description='Train Brain Tumor Classification Models')
    parser.add_argument('--data_dir', type=str, default='data', help='Path to dataset')
    parser.add_argument('--model', type=str, choices=['attention', 'xception', 'all'], 
                       default='all', help='Which model to train')
    
    args = parser.parse_args()
    
    # Check data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory '{data_dir}' not found!")
        print("Please ensure you have downloaded the dataset and placed it in the correct location.")
        return
    
    # Create data pipeline
    pipeline = EfficientDataPipeline(data_dir)
    train_gen, val_gen = pipeline.create_data_generators()
    
    if args.model in ['attention', 'all']:
        print("Training Attention CNN...")
        attention_cnn = EfficientCNN()
        model = attention_cnn.build_model()
        
        trainer = AdvancedTrainer(model, train_gen, val_gen)
        trainer.train_model('attention_cnn', epochs=50)
        
        print("Attention CNN training completed!")
    
    if args.model in ['xception', 'all']:
        print("Training Xception model...")
        xception = AdvancedXception()
        model, base_model = xception.build_model()
        
        trainer = AdvancedTrainer(model, train_gen, val_gen)
        trainer.train_model('xception', epochs=30)
        
        # Fine-tune
        model = xception.fine_tune(model, base_model)
        trainer = AdvancedTrainer(model, train_gen, val_gen)
        trainer.train_model('xception_finetuned', epochs=20)
        
        print("Xception model training completed!")

if __name__ == "__main__":
    main()
