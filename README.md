# Alzheimer's MRI Classification

A deep learning course project comparing a custom convolutional neural network
with transfer learning approaches for four-class classification of brain MRI images.

Developed by Tongyang (Jason) Wang for CSCI S-89: Deep Learning,
Harvard Summer School, Summer 2026.

## Project Overview

This project investigates how model architecture, optimization, and transfer
learning affect classification performance on an imbalanced MRI image dataset.

The experiments compare:
- A custom CNN with optimizer, learning-rate, and L2 regularization tuning
- An ImageNet-pretrained EfficientNetB0 with a frozen backbone
- A fine-tuned EfficientNetB0 with selected layers unfrozen

## Dataset

The project uses the `OriginalDataset` portion of the
[Augmented Alzheimer MRI Dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset).

The four dataset labels are:
- NonDemented
- VeryMildDemented
- MildDemented
- ModerateDemented

The dataset author's pre-augmented images are not used.
Images are divided into stratified training, validation, and test sets
with a 70/15/15 split.

Dataset files are downloaded separately through Kaggle and are not included
in this repository.

## Methods and Evaluation

- Exploratory analysis of image characteristics and class imbalance
- Training-time data augmentation and class weighting
- Validation-based hyperparameter selection
- Early stopping and model checkpointing
- Evaluation using accuracy, balanced accuracy, macro F1,
  class-level precision and recall, and confusion matrices

## Repository Contents

- `Alzheimers_MRI_Classification.ipynb`: Data preparation, model training,
  evaluation, and visualization
- `report/`: Final project report
- `presentation/`: Project presentation

## Running the Notebook

The notebook is designed for Google Colab.

1. Upload the notebook to Colab and select a GPU runtime.
2. Configure Kaggle authentication when prompted.
3. Update the Google Drive output directory to your own location.
4. Run the cells sequentially.

Main dependencies include TensorFlow/Keras, scikit-learn, NumPy,
pandas, Matplotlib, Pillow, and the Kaggle CLI.

## Limitations

The current experiments use an image-level split rather than a verified
patient-level split. Performance should therefore be interpreted as
dataset-specific image classification results, not evidence of generalization
to unseen patients or clinical settings.

This project is for educational purposes and is not intended for clinical use.
