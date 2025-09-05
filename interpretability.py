import tensorflow as tf
import numpy as np
import cv2
from typing import Tuple

class ModelInterpretability:
    """Efficient model interpretability with Grad-CAM"""
    
    def __init__(self, model: tf.keras.Model):
        self.model = model
        
    def generate_gradcam(self, image: np.ndarray, layer_name: str = None) -> np.ndarray:
        """Generate Grad-CAM visualization efficiently"""
        # Find last conv layer if not specified
        if layer_name is None:
            for layer in reversed(self.model.layers):
                if len(layer.output_shape) == 4:
                    layer_name = layer.name
                    break
        
        # Create grad model
        grad_model = tf.keras.models.Model(
            [self.model.inputs], 
            [self.model.get_layer(layer_name).output, self.model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(image)
            class_channel = predictions[:, tf.argmax(predictions[0])]
        
        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def visualize_saliency(self, image: np.ndarray, heatmap: np.ndarray, 
                          alpha: float = 0.4) -> np.ndarray:
        """Create saliency visualization"""
        # Resize heatmap to match image
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Superimpose
        superimposed = heatmap * alpha + image * (1 - alpha)
        return np.uint8(superimposed)
