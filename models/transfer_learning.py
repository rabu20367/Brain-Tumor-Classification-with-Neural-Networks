import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras import layers, Model
from typing import Tuple

class AdvancedXception:
    """Optimized Xception with custom head for medical imaging"""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (512, 512, 3), 
                 num_classes: int = 4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        
    def build_model(self) -> Tuple[Model, Model]:
        """Build Xception model with custom classification head"""
        # Load pre-trained Xception
        base_model = Xception(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Custom classification head
        inputs = layers.Input(shape=self.input_shape)
        x = base_model(inputs, training=False)
        
        # Global pooling
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        
        # Multi-scale features
        x1 = layers.Dense(512, activation='relu')(x)
        x1 = layers.Dropout(0.3)(x1)
        
        x2 = layers.Dense(256, activation='relu')(x)
        x2 = layers.Dropout(0.3)(x2)
        
        # Combine features
        combined = layers.Concatenate()([x1, x2])
        combined = layers.Dense(512, activation='relu')(combined)
        combined = layers.Dropout(0.4)(combined)
        
        outputs = layers.Dense(self.num_classes, activation='softmax')(combined)
        
        model = Model(inputs, outputs)
        
        # Compile
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        return model, base_model
    
    def fine_tune(self, model: Model, base_model: Model, 
                  fine_tune_at: int = 100) -> Model:
        """Fine-tune the model"""
        base_model.trainable = True
        
        # Unfreeze layers
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
            
        # Recompile with lower learning rate
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        return model
