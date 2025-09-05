# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Test the Installation
```bash
python demo.py
```

### 3. Run the Streamlit App
```bash
streamlit run streamlit_app.py
```

### 4. Train Your Own Models (Optional)
```bash
# Prepare your data in the following structure:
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

# Train models
python train.py --data_dir data --model all
```

## 🎯 What You Get

- **Attention CNN**: Custom architecture with self-attention (12M parameters)
- **Xception Model**: Transfer learning with custom head (22M parameters)
- **Uncertainty Quantification**: Monte Carlo dropout for confidence scores
- **Grad-CAM Visualization**: See what the model focuses on
- **AI Explanations**: Gemini-powered medical insights
- **Production Ready**: Optimized for deployment

## 📊 Expected Performance

- **Accuracy**: 99%+ with Xception
- **Inference Time**: <100ms on GPU
- **Model Size**: <100MB optimized

## 🔧 Key Features

1. **Efficient Data Pipeline**: Optimized preprocessing
2. **Advanced Architecture**: Self-attention mechanisms
3. **Transfer Learning**: Xception with custom head
4. **Model Interpretability**: Grad-CAM visualization
5. **Uncertainty Estimation**: Confidence scores
6. **AI Explanations**: Medical insights via Gemini
7. **Production Ready**: Quantization and optimization

## 🎮 Try It Now

1. Run `python demo.py` to see the models in action
2. Open `streamlit_app.py` in your browser
3. Upload a brain MRI image
4. Get instant predictions with explanations!

## 📁 Project Structure

```
brain-tumor-classification/
├── models/           # Neural network architectures
├── tests/            # Unit tests
├── data/             # Your dataset goes here
├── outputs/          # Training outputs
├── streamlit_app.py  # Main web application
├── train.py          # Training script
├── demo.py           # Quick demo
└── README.md         # Full documentation
```

## 🆘 Need Help?

- Check the full `README.md` for detailed documentation
- Run `python -m pytest tests/ -v` to verify everything works
- Check the demo output for expected behavior

Happy coding! 🧠✨
