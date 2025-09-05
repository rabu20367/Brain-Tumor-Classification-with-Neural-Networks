import tensorflow as tf
import numpy as np
from pathlib import Path
from typing import Tuple, Generator
import config

class EfficientDataPipeline:
    """Optimized data pipeline with minimal overhead"""
    
    def __init__(self, data_dir: Path, target_size: Tuple[int, int] = (512, 512)):
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.class_names = config.CONFIG["class_names"]
        
    def create_generators(self, validation_split: float = 0.2) -> Tuple[Generator, Generator]:
        """Create optimized data generators"""
        # Single augmentation pipeline for efficiency
        train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            validation_split=validation_split
        )
        
        # Training generator
        train_gen = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.target_size,
            batch_size=config.CONFIG["batch_size"],
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        val_gen = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.target_size,
            batch_size=config.CONFIG["batch_size"],
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        return train_gen, val_gen
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Efficient image preprocessing"""
        # Resize and normalize in one step
        image = tf.image.resize(image, self.target_size)
        image = tf.cast(image, tf.float32) / 255.0
        return tf.expand_dims(image, 0)
