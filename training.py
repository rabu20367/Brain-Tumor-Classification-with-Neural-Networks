import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from typing import Generator, Tuple
import config

class AdvancedTrainer:
    """Efficient training system with advanced callbacks"""
    
    def __init__(self, model: tf.keras.Model, train_gen: Generator, val_gen: Generator):
        self.model = model
        self.train_gen = train_gen
        self.val_gen = val_gen
        
    def get_callbacks(self, model_name: str) -> list:
        """Get optimized callbacks"""
        return [
            EarlyStopping(
                monitor='val_accuracy',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                f'models/{model_name}_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
    
    def train_model(self, model_name: str, epochs: int = 50) -> tf.keras.callbacks.History:
        """Train model with optimized settings"""
        callbacks = self.get_callbacks(model_name)
        
        history = self.model.fit(
            self.train_gen,
            epochs=epochs,
            validation_data=self.val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self) -> dict:
        """Evaluate model performance"""
        results = self.model.evaluate(self.val_gen, verbose=0)
        return dict(zip(self.model.metrics_names, results))
