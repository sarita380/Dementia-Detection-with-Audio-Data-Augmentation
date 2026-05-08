# Dementia Detection Using Deep Learning and Audio Data Augmentation

This project explores the use of Deep Learning and Audio Processing techniques to detect dementia from speech recordings using transformer-based neural networks and audio data augmentation.

## Project Overview
The goal of this project is to improve dementia detection accuracy in low-resource medical datasets by applying dynamic audio augmentation techniques and fine-tuning a pretrained Wav2Vec 2.0 model.

The system analyzes speech recordings to identify acoustic patterns associated with cognitive decline and dementia.

## Features
- Speech-based dementia classification
- Audio preprocessing and normalization
- Dynamic audio augmentation pipeline
- Fine-tuning of Wav2Vec 2.0 transformer model
- Training and validation performance analysis
- Confusion matrix and ROC curve evaluation
- Precision, Recall, F1-score, and Accuracy tracking

## Audio Augmentation Techniques
The project applies stochastic audio augmentation to reduce overfitting and improve model generalization:
- Gaussian Noise Injection
- Time Stretching
- Pitch Shifting
- Audio Resampling
- Audio Normalization

## Deep Learning Pipeline
Speech Dataset
→ Audio Preprocessing
→ Data Augmentation
→ Feature Extraction
→ Train/Validation Split
→ Deep Learning Model Training
→ Model Evaluation
→ Performance Analysis

## Technologies Used
- Python
- PyTorch
- Hugging Face Transformers
- Wav2Vec 2.0
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Audiomentations

## Results
### First Training Run (22 Epochs)
- Accuracy: 0.77
- Precision: 0.77
- Recall: 0.77
- F1 Score: 0.77

### Second Training Run (40 Epochs)
- Accuracy: 0.8125
- Precision: 0.836
- Recall: 0.791
- F1 Score: 0.812

The augmented training pipeline improved model generalization and overall classification performance compared to the baseline model.

## Visual Analysis
The project includes:
- Confusion Matrix
- Training and Validation Loss Curves
- Accuracy Curves
- ROC Curve
- Augmentation Probability Ablation Study

## Learning Outcomes
- Deep learning for medical speech classification
- Transformer-based audio processing
- Audio data augmentation techniques
- Model evaluation and performance analysis
- Overfitting reduction strategies for small datasets

## Authors
Sara Aliaga
David Quintanilla  
Ian Hopkins  
Josh Crawford  

