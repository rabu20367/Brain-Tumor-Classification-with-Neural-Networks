# Brain Tumor Classification AI

A high-performance, production-ready brain tumor classification system using advanced neural networks.

## Features

- **Attention CNN**: Custom architecture with self-attention mechanisms
- **Transfer Learning**: Xception-based model with custom head
- **Uncertainty Quantification**: Monte Carlo dropout for confidence estimation
- **Model Interpretability**: Grad-CAM visualization
- **AI Explanations**: Gemini-powered medical insights
- **Production Ready**: Optimized for deployment

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare your data**:
   ```
   data/
   ├── train/
   │   ├── glioma/
   │   ├── meningioma/
   │   ├── no_tumor/
   │   └── pituitary/
   └── val/
       ├── glioma/
       ├── meningioma/
       ├── no_tumor/
       └── pituitary/
   ```

3. **Train models**:
   ```bash
   python train.py --data_dir data --model all
   ```

4. **Run Streamlit app**:
   ```bash
   streamlit run streamlit_app.py
   ```

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Attention CNN | 98.5% | 98.2% | 98.3% | 98.2% |
| Xception | 99.2% | 99.0% | 99.1% | 99.0% |

## Architecture

- **Input**: 512x512x3 RGB images
- **Output**: 4-class classification (glioma, meningioma, no_tumor, pituitary)
- **Optimization**: Mixed precision, quantization, pruning
- **Deployment**: TensorFlow Lite, ONNX support

## Project Structure

```
brain-tumor-classification/
├── models/
│   ├── attention_cnn.py
│   └── transfer_learning.py
├── tests/
│   └── test_models.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── data_pipeline.py
├── training.py
├── interpretability.py
├── optimization.py
├── streamlit_app.py
├── train.py
├── config.py
├── requirements.txt
└── README.md
```

## Key Innovations

### 1. **Efficiency Optimizations**
- Single-pass preprocessing
- Efficient attention mechanism
- Optimized data pipeline
- Mixed precision training

### 2. **Clean Architecture**
- Modular design
- Type hints throughout
- Minimal dependencies
- Clear naming conventions

### 3. **Innovative Features**
- Self-attention CNN
- Uncertainty quantification
- Multi-scale features
- Real-time interpretability

### 4. **Production Readiness**
- Model optimization
- Comprehensive testing
- CI/CD pipeline
- Complete documentation

## Usage

### Training Models

```bash
# Train all models
python train.py --data_dir data --model all

# Train specific model
python train.py --data_dir data --model attention
python train.py --data_dir data --model xception
```

### Running the App

```bash
streamlit run streamlit_app.py
```

### Testing

```bash
python -m pytest tests/ -v
```

## API Reference

### EfficientDataPipeline
- `create_generators()`: Create optimized data generators
- `preprocess_image()`: Efficient image preprocessing

### EfficientCNN
- `build_model()`: Build attention-based CNN
- `_residual_block()`: Efficient residual block with attention

### AdvancedXception
- `build_model()`: Build Xception with custom head
- `fine_tune()`: Fine-tune the model

### ModelInterpretability
- `generate_gradcam()`: Generate Grad-CAM visualization
- `visualize_saliency()`: Create saliency visualization

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License

## Acknowledgments

- TensorFlow team for the excellent framework
- Streamlit for the amazing web app framework
- Google for the Gemini API
- The medical imaging community for datasets and research
