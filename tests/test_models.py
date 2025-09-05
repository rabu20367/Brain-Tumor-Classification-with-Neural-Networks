import unittest
import numpy as np
import tensorflow as tf
from models.attention_cnn import EfficientCNN
from models.transfer_learning import AdvancedXception

class TestModels(unittest.TestCase):
    """Test model functionality"""
    
    def setUp(self):
        self.input_shape = (512, 512, 3)
        self.num_classes = 4
        
    def test_attention_cnn(self):
        """Test Attention CNN model"""
        cnn = EfficientCNN(self.input_shape, self.num_classes)
        model = cnn.build_model()
        
        # Test model structure
        self.assertEqual(model.input_shape, (None, *self.input_shape))
        self.assertEqual(model.output_shape, (None, self.num_classes))
        
        # Test forward pass
        dummy_input = np.random.random((1, *self.input_shape))
        output = model(dummy_input)
        self.assertEqual(output.shape, (1, self.num_classes))
        
    def test_xception_model(self):
        """Test Xception model"""
        xception = AdvancedXception(self.input_shape, self.num_classes)
        model, base_model = xception.build_model()
        
        # Test model structure
        self.assertEqual(model.input_shape, (None, *self.input_shape))
        self.assertEqual(model.output_shape, (None, self.num_classes))
        
        # Test forward pass
        dummy_input = np.random.random((1, *self.input_shape))
        output = model(dummy_input)
        self.assertEqual(output.shape, (1, self.num_classes))

if __name__ == '__main__':
    unittest.main()
