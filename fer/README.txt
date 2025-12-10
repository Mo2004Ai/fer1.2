Face Emotion Recognition

A deep learning–based application for real-time facial emotion recognition using PyTorch and Flask.

 Project Structure
fem/
│── kagglehub/          # Downloaded dataset from Kaggle
│── model_saved/        # Trained PyTorch models (.pt)
│── static/             # uploaded images
│── templates/          # HTML templates (Flask)
│── app.py              # Flask web application
│── config.py           # Paths, device selection, global config
│── dataset.py          # RAF-DB + transforms
│── model_setup.py      # Model loading utilities
│── model.py            # Deep learning model architecture
│── train.py            # Model training script

Model Overview

The project uses a custom CNN-based model (implemented in model.py) designed for emotion classification.
The number of output classes is automatically detected based on the dataset.

 Training Pipeline

Training code handles:

Loading the aligned FER dataset

Applying WeightedRandomSampler to fix class imbalance

Preparing training/validation DataLoaders

Initializing the emotion model

Optimizing using Adam + label-smoothed CrossEntropyLoss

Saving the trained model to model_saved/

Run training:

python train.py

 Web Application

The frontend is built with Flask (app.py).
It allows users to:

open camera and predicted emotion of face

Upload an image

Run inference using the trained model

Display the predicted emotion on screen

To start the app:

python app.py


The app uses:

templates/ → HTML pages

static/uploads/ → User uploaded images

model_setup.py → Loads the saved model for inference

 Configuration

All global paths and device selection (CPU/GPU) are inside:

config.py


This ensures that the project works on any machine without changing paths manually.

 Requirements

Create environment and install dependencies:

pip install -r requirements.txt

 Dataset

The project uses the RAF-DB dataset downloaded via:

kagglehub/


You may replace it with any FER dataset as long as the folder structure matches what dataset.py expects.

 Features

Real-time emotion recognition

Deep learning model using PyTorch

Flask web interface

Automatic GPU/CPU device detection

Balanced training via class weighting

Clean and modular project structure

 Team

Muhammed Hussien — Model training integration, overall project structure

Abdelrahman Ahmed — Data Preparation for Training

Ahmed Khaled — Flask web application 

Muhammed Yehia — Model Preparation

Muhammed Mansour — Data Preprocessing

 How to Run Everything

Train the model:

python train.py


After training, make sure model_saved/Emotion_Model1.pt exists.

Run the web app:

python app.py


Open browser at:

"http://127.0.0.1:5000"