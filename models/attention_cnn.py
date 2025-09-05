import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import Tuple

class AttentionBlock(layers.Layer):
    """Efficient self-attention mechanism"""
    
    def __init__(self, filters: int, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        
    def build(self, input_shape):
        # Ensure we have the right number of filters
        self.filters = min(self.filters, input_shape[-1])
        self.query = layers.Dense(self.filters // 8)
        self.key = layers.Dense(self.filters // 8)
        self.value = layers.Dense(self.filters)
        self.gamma = self.add_weight(name='gamma', initializer='zeros')
        
    def call(self, inputs):
        # Flatten spatial dimensions for attention
        batch_size = tf.shape(inputs)[0]
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        channels = tf.shape(inputs)[3]
        
        # Reshape to (batch, height*width, channels)
        x_flat = tf.reshape(inputs, [batch_size, height * width, channels])
        
        q = self.query(x_flat)
        k = self.key(x_flat)
        v = self.value(x_flat)
        
        attention = tf.nn.softmax(tf.matmul(q, k, transpose_b=True))
        out = tf.matmul(attention, v)
        
        # Reshape back to original shape
        out = tf.reshape(out, [batch_size, height, width, self.filters])
        
        return self.gamma * out + inputs

class EfficientCNN:
    """Streamlined CNN with attention and residual connections"""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (512, 512, 3), 
                 num_classes: int = 4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        
    def _residual_block(self, x, filters: int, strides: int = 1):
        """Efficient residual block with attention"""
        shortcut = x
        
        x = layers.Conv2D(filters, 3, strides=strides, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        x = layers.Conv2D(filters, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Apply attention
        x = AttentionBlock(filters)(x)
        
        # Adjust shortcut to match output dimensions
        if strides > 1 or shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, strides=strides)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)
        
        x = layers.Add()([x, shortcut])
        return layers.Activation('relu')(x)
    
    def build_model(self) -> Model:
        """Build the complete model"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Stem
        x = layers.Conv2D(32, 7, strides=2, padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # Residual blocks
        x = self._residual_block(x, 64)
        x = self._residual_block(x, 64)
        x = layers.MaxPooling2D(2)(x)
        
        x = self._residual_block(x, 128)
        x = self._residual_block(x, 128)
        x = layers.MaxPooling2D(2)(x)
        
        x = self._residual_block(x, 256)
        x = self._residual_block(x, 256)
        x = layers.MaxPooling2D(2)(x)
        
        x = self._residual_block(x, 512)
        x = self._residual_block(x, 512)
        
        # Global pooling and classifier
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        
        # Compile with optimized settings
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=0.001, weight_decay=1e-4),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        return model
