# Diabetic Retinopathy Severity Screening Using Deep Learning

## 1. Project Overview

Diabetic Retinopathy (DR) is a diabetes-related eye disease that damages the blood vessels in the retina and can eventually lead to vision impairment or blindness. Early detection and timely medical intervention are essential to prevent the progression of the disease.

This project, **Diabetic Retinopathy Severity Screening**, focuses on developing a deep-learning-based system capable of analysing retinal fundus images and classifying the severity of Diabetic Retinopathy into five different stages.

The project uses Convolutional Neural Networks (CNNs), specifically a pretrained **ResNet-18 architecture**, and explores four different loss-function approaches to improve classification performance on an imbalanced medical imaging dataset.

The system is designed as a screening and decision-support solution that can assist in identifying potential cases of diabetic retinopathy and highlighting images that require further specialist evaluation.

A major focus of the project is not only achieving high classification accuracy but also understanding how different training strategies affect the detection of severe and proliferative diabetic retinopathy.

### Key Highlights

- Deep-learning-based medical image classification.
- Five-class Diabetic Retinopathy severity detection.
- Transfer learning using pretrained ResNet-18.
- Comparison of four different loss-function approaches.
- Handling class imbalance through loss-function experimentation.
- Image preprocessing and data augmentation.
- Model evaluation using multiple classification metrics.
- Emphasis on identifying high-risk retinal conditions.

---

## 2. Problem Statement

Diabetic Retinopathy is often difficult to identify during its early stages because noticeable symptoms may not appear immediately. Traditional diagnosis requires retinal examination by trained medical professionals, which can make large-scale screening challenging.

The objective of this project is to develop an automated image-classification system that analyses retinal fundus photographs and predicts the corresponding severity level of Diabetic Retinopathy.

The project specifically addresses the following challenges:

1. **Multi-class classification:** Distinguishing between five different stages of diabetic retinopathy rather than performing simple disease/no-disease classification.
2. **Class imbalance:** The dataset contains significantly more images belonging to certain severity levels than others.
3. **Medical classification sensitivity:** Incorrectly classifying severe cases as mild or normal can have significant consequences.
4. **Feature extraction:** Identifying relevant retinal characteristics using deep-learning techniques.
5. **Model comparison:** Investigating how different loss functions influence classification performance.

---

## 3. Project Objectives

The primary objectives are:

- Develop a deep-learning model capable of classifying retinal fundus images into five severity categories.
- Apply transfer learning to leverage pretrained image-recognition capabilities.
- Implement and compare four different loss-function approaches.
- Investigate the impact of class imbalance on model performance.
- Evaluate models using accuracy, precision, recall, F1-score and confusion matrices.
- Identify a suitable model based on experimental performance.
- Develop a screening-oriented prediction workflow that can provide understandable results to users.

---

## 4. Dataset Description

### Dataset Used

**APTOS 2019 Blindness Detection Dataset**

The project uses the APTOS 2019 Blindness Detection dataset, which contains retinal fundus photographs labelled according to the severity of diabetic retinopathy.

The dataset contains 3,662 retinal images distributed across five severity categories.

Each image is associated with a numerical diagnosis label ranging from 0 to 4.

### Classification Categories

| Label | Severity | Description |
|---|---|---|
| 0 | No DR | No visible signs of diabetic retinopathy. |
| 1 | Mild | Mild non-proliferative diabetic retinopathy. |
| 2 | Moderate | Moderate non-proliferative diabetic retinopathy. |
| 3 | Severe | Severe non-proliferative diabetic retinopathy. |
| 4 | Proliferative DR | Advanced diabetic retinopathy involving abnormal blood vessel growth. |

### Dataset Distribution

| Class | Number of Images |
|---|---:|
| No DR (0) | 1,805 |
| Mild (1) | 370 |
| Moderate (2) | 999 |
| Severe (3) | 193 |
| Proliferative DR (4) | 295 |
| **Total** | **3,662** |

The dataset exhibits significant class imbalance, with the No DR category containing considerably more images than the Mild and Severe categories.

This imbalance can cause a model to favour majority classes during training, potentially reducing its ability to recognise less frequently occurring severity levels.

### Dataset Splitting

The dataset was divided into three subsets:

| Dataset | Number of Images |
|---|---:|
| Training | 2,563 |
| Validation | 549 |
| Testing | 550 |
| **Total** | **3,662** |

- **Training set:** Used to train the neural network and learn image features.
- **Validation set:** Used to monitor model performance and support model development.
- **Testing set:** Used for final performance evaluation on unseen images.

No random oversampling or undersampling was performed. Instead, different loss functions were explored to investigate their ability to address class imbalance.

---

## 5. Technology Stack

The project uses Python and the PyTorch deep-learning ecosystem for model development, training and evaluation.

### Programming Language

- **Python:** Primary programming language used for data processing, model development, training and evaluation.

### Deep Learning and Computer Vision

- **PyTorch:** Used to build, train and manage neural network models.
- **Torchvision:** Used for image transformations, preprocessing, pretrained model architectures and computer vision utilities.
- **ResNet-18:** Convolutional Neural Network architecture used as the primary feature extractor and classifier.

### Image Processing

- Image resizing.
- Tensor conversion.
- Image normalization.
- Random horizontal flipping.
- Random rotation.
- Brightness and contrast augmentation.

### Development Environment

- Python 3.14.2
- PyTorch 2.14.0 (CPU build)
- Torchvision 0.29.0 (CPU build)
- CPU-based model training.

### Model Evaluation

The project uses classification evaluation techniques, including:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Classification reports.
- Confusion matrices.

*Note: Add the exact versions of any additional libraries, such as NumPy, Pandas, scikit-learn and Matplotlib, from the project's actual dependency environment.*

---

## 6. Methodology and Implementation

The project follows a structured machine-learning pipeline consisting of dataset preparation, preprocessing, model development, training, validation and evaluation.

### 6.1 Data Preprocessing

Before being passed to the neural network, all retinal images undergo preprocessing to ensure consistent input dimensions and numerical representation.

The following operations are performed:

**1. Image Resizing**

All images are resized to 224 × 224 pixels.

This ensures that every image has a consistent input dimension compatible with the ResNet-18 architecture.

**2. Tensor Conversion**

Images are converted into PyTorch tensors so they can be processed by the neural network.

**3. Image Normalization**

ImageNet normalization is applied using the pretrained model's standard mean and standard deviation values.

Mean:

`[0.485, 0.456, 0.406]`

Standard deviation:

`[0.229, 0.224, 0.225]`

Normalization helps maintain a consistent input distribution compatible with the pretrained ResNet-18 weights.

### 6.2 Data Augmentation

Data augmentation is applied to training images to improve generalization and reduce overfitting.

The training transformations include:

| Transformation | Configuration |
|---|---|
| Resize | 224 × 224 |
| Random Horizontal Flip | Probability = 0.5 |
| Random Rotation | ±10 degrees |
| Color Jitter | Brightness = 0.2 |
| Color Jitter | Contrast = 0.2 |
| Tensor Conversion | Applied |
| Normalization | ImageNet statistics |

Random transformations expose the model to slightly different versions of training images, helping it learn more robust visual features.

**Important:** Random augmentation is applied only to the training dataset. Validation and testing images undergo resizing, tensor conversion and normalization without random transformations.

---

## 7. Model Architecture: ResNet-18

The project uses **ResNet-18 (Residual Network with 18 layers)** as the underlying architecture for all four model experiments.

ResNet-18 is a convolutional neural network that uses residual connections to improve the training of deep neural networks.

### Why ResNet-18?

Traditional deep neural networks can experience the vanishing gradient problem, where gradients become increasingly small as they propagate backwards through multiple layers.

ResNet addresses this problem through residual connections, which allow information and gradients to bypass certain convolutional layers.

A residual block learns a residual mapping:

`Output = F(x) + x`

Where:

- `x` represents the original input.
- `F(x)` represents the transformations learned by the convolutional layers.
- The addition combines the transformed features with the original input.

### Transfer Learning

Instead of training the entire network from scratch, the project uses pretrained ResNet-18 weights.

The pretrained network already contains useful visual feature representations learned from the ImageNet dataset.

The original classification layer is modified to produce five output classes corresponding to the five stages of diabetic retinopathy.

This approach allows the model to reuse previously learned image features and adapt them to retinal image classification.

### Model Configuration

- Architecture: ResNet-18.
- Input image size: 224 × 224.
- Output classes: 5.
- Batch size: 16.
- Training device: CPU.
- Pretrained weights: ImageNet.

---

## 8. Model Training and Experiments

Four different model variants were developed using the same underlying ResNet-18 architecture.

The primary difference between these experiments is the loss function used during training.

The purpose of these experiments is to investigate how different loss functions affect classification performance, particularly when dealing with imbalanced medical image datasets.

### Model 1: Standard Cross-Entropy Loss

**Cross-Entropy Loss** is a commonly used loss function for multi-class classification problems.

It measures the difference between the predicted probability distribution and the actual class label.

The model learns by minimizing the classification error across the training samples.

Cross-Entropy provides the baseline against which the other experimental approaches are compared.

**Purpose:** Establish baseline performance using a conventional multi-class classification approach.

### Model 2: Focal Loss

Focal Loss is designed to address class imbalance and the dominance of easily classified examples during training.

It modifies the standard cross-entropy loss by introducing a focusing parameter.

The general formulation is:

`FL(p_t) = -α_t(1 - p_t)^γ log(p_t)`

Where:

- `p_t` represents the predicted probability of the correct class.
- `α_t` represents a weighting factor.
- `γ` is the focusing parameter.

In this project, the focusing parameter was configured as:

`γ = 2`

Focal Loss reduces the contribution of well-classified examples and places relatively greater emphasis on difficult examples.

**Purpose:** Investigate whether focusing on difficult training examples improves classification of underrepresented severity categories.

### Model 3: Weighted Cross-Entropy Loss

Weighted Cross-Entropy modifies the standard cross-entropy loss by assigning different importance to different classes.

Since the dataset contains an unequal number of images across the five severity categories, class weights can help prevent the model from treating every classification error as equally important.

The weighted loss is:

`L = -w_y log(p_y)`

Where:

- `w_y` is the weight assigned to the actual class.
- `p_y` is the predicted probability of the correct class.

Errors involving classes with higher assigned weights contribute more significantly to the overall loss.

**Purpose:** Improve the model's ability to learn from underrepresented severity categories without changing the original dataset distribution.

### Model 4: Ordinal Binary Cross-Entropy Loss

Unlike ordinary multi-class classification, diabetic retinopathy severity has an inherent ordering.

For example:

No DR < Mild < Moderate < Severe < Proliferative DR

Ordinal classification takes this ordering into account.

Instead of treating all five categories as completely independent classes, the ordinal approach models the progression across severity thresholds.

The project uses an ordinal binary cross-entropy approach with four threshold-based output units.

The four outputs represent whether the severity level exceeds successive class thresholds.

**Purpose:** Investigate whether incorporating the natural ordering of diabetic retinopathy severity improves classification performance.

---

## 9. Model Comparison and Experimental Results

All four model variants were evaluated using the same five-class classification task.

The testing results are summarized below.

| Model | Test Accuracy | Weighted F1 |
|---|---:|---:|
| Standard Cross-Entropy | 81.45% | 0.8142 |
| Focal Loss (γ = 2) | 79.27% | Not listed |
| Weighted Cross-Entropy | **82.00%** | **0.8155** |
| Ordinal BCE | 66.55% | Not listed |

### Additional Recall Observations

| Model | Severe Recall | PDR Recall |
|---|---:|---:|
| Standard Cross-Entropy | 45% | 55% |
| Focal Loss | 41% | 48% |
| Weighted Cross-Entropy | **55%** | 41% |
| Ordinal BCE | 38% | 2% |

### Interpretation

**Standard Cross-Entropy**

The baseline model achieved an accuracy of 81.45%, establishing a strong starting point for the experiments.

However, its recall for Severe DR was relatively low, indicating that some advanced cases were being classified into other categories.

**Focal Loss**

Focal Loss achieved an accuracy of 79.27%.

Despite being designed to emphasize difficult examples, it did not outperform the baseline or weighted cross-entropy approach in these experiments.

**Weighted Cross-Entropy**

Weighted Cross-Entropy achieved the highest test accuracy of 82.00% and the highest reported weighted F1-score of 0.8155.

It also improved Severe DR recall to 55%, compared with 45% for the baseline model.

However, its Proliferative DR recall was 41%, lower than the baseline's 55%.

This highlights an important trade-off: improving the detection of one high-risk category does not automatically improve the detection of every high-risk category.

**Ordinal BCE**

The ordinal approach achieved an accuracy of 66.55%.

Its Proliferative DR recall was particularly low at 2%, demonstrating that incorporating class ordering did not produce satisfactory results in this experimental configuration.

### Selected Model

Weighted Cross-Entropy was selected as the strongest overall experimental candidate based on its accuracy and weighted F1-score.

However, overall accuracy alone is not sufficient to establish clinical suitability.

The lower Proliferative DR recall remains an important limitation and requires further investigation.

---

## 10. Evaluation Methodology

Model evaluation is performed using a separate test dataset containing 550 images.

The evaluation process involves generating predictions for unseen images and comparing them against their actual labels.

The following metrics are used:

### 10.1 Accuracy

Accuracy measures the proportion of correctly classified images among all tested images.

`Accuracy = Correct Predictions / Total Predictions`

It provides an overall indication of model performance.

### 10.2 Precision

Precision measures how many images predicted as belonging to a particular class actually belong to that class.

`Precision = TP / (TP + FP)`

Where:

- TP = True Positives.
- FP = False Positives.

### 10.3 Recall

Recall measures the proportion of actual examples of a class that the model correctly identifies.

`Recall = TP / (TP + FN)`

Where FN represents False Negatives.

Recall is particularly important in medical screening because failing to identify an advanced disease can delay further medical evaluation.

### 10.4 F1-Score

F1-score represents the harmonic mean of precision and recall.

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

Weighted F1-score accounts for the number of samples belonging to each class when calculating the overall score.

### 10.5 Confusion Matrix

A confusion matrix provides a detailed breakdown of correct and incorrect predictions across all five severity categories.

It helps identify which categories are frequently confused with one another.

For example, a severe case incorrectly classified as moderate represents a different concern from a moderate case incorrectly classified as mild.

This makes confusion matrices particularly useful for analysing medical classification systems.

---

## 11. Application Functionality and Screening Workflow

The application is designed around an image-based screening workflow.

The intended user journey is:

1. **Image Upload:** The user provides a retinal fundus image for analysis.
2. **Image Preview:** The uploaded image can be reviewed before analysis.
3. **Preprocessing:** The image is resized and normalized to match the model's input requirements.
4. **Model Inference:** The processed image is passed through the trained ResNet-18 model.
5. **Classification:** The model generates predictions across the five severity categories.
6. **Decision Layer:** The predicted severity is translated into an understandable screening outcome.
7. **Result Presentation:** The user receives the corresponding severity classification and screening guidance.

### User-Facing Severity Interpretation

The system retains all five classes internally while treating the two most advanced stages as high-risk outcomes in its screening interpretation.

| Predicted Class | Screening Interpretation |
|---|---|
| No DR | No DR detected by the model |
| Mild | Mild DR |
| Moderate | Moderate DR |
| Severe | Consult an expert |
| Proliferative DR | Consult an expert |

Both Severe and Proliferative DR are mapped to the same user-facing recommendation because both require specialist attention.

This decision-layer approach preserves the five-class model while simplifying the screening outcome.

**Note:** The user-facing mapping is a screening recommendation, not a medical diagnosis. It should not be interpreted as confirmation that a patient is free from disease.

---

## 12. Project Structure

The following is a logical representation of the core model-development files. The final repository should reflect the actual filenames and application directories.

```text
Diabetic-Retinopathy-Screening/
│
├── data/
│   ├── train.csv
│   └── train_images/
│
├── models/
│   └── best_model.pth
│
├── split_dataset.py
├── dataset.py
├── transforms.py
├── dataloaders.py
├── model.py
├── train.py
├── test.py
│
├── README.md
└── requirements.txt
```

### File Descriptions

| File | Responsibility |
|---|---|
| `split_dataset.py` | Prepares the training, validation and testing splits. |
| `dataset.py` | Loads retinal images and their corresponding labels. |
| `transforms.py` | Defines image preprocessing and augmentation. |
| `dataloaders.py` | Creates PyTorch DataLoaders for model training and evaluation. |
| `model.py` | Defines the ResNet-18-based classification architecture. |
| `train.py` | Handles model training and optimization. |
| `test.py` | Evaluates model predictions using classification metrics. |
| `best_model.pth` | Stores trained model weights. |
| `requirements.txt` | Contains the project's Python dependencies. |

---

## 13. Installation and Setup

### Prerequisites

- Python 3.14.2.
- pip package manager.
- PyTorch.
- Torchvision.
- A CPU or compatible GPU environment.
- APTOS 2019 dataset.

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Diabetic-Retinopathy-Screening
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Ensure that the installed PyTorch and Torchvision versions are compatible with the project's implementation.

### Step 4: Prepare the Dataset

Download the APTOS 2019 Blindness Detection dataset and place its image files and corresponding CSV labels in the appropriate dataset directory.

Ensure that the image paths referenced in the dataset-loading scripts are correctly configured.

### Step 5: Train the Model

Run the training script corresponding to the desired model configuration.

```bash
python train.py
```

The training configuration should be set to the desired loss-function experiment.

### Step 6: Evaluate the Model

```bash
python test.py
```

The evaluation process generates classification predictions and calculates the relevant performance metrics.

*The commands above describe the core training workflow. Update them if the final repository uses separate entry-point scripts for the four experiments or a different application launcher.*

---

## 14. Challenges and Limitations

Several challenges were encountered during the development of this project.

### 14.1 Dataset Imbalance

The APTOS dataset contains significantly fewer examples of certain severity categories.

This makes it difficult for the model to learn equally effective representations of all five classes.

### 14.2 Severe Disease Underestimation

One of the most important challenges is the incorrect classification of advanced diabetic retinopathy into less severe categories.

This is particularly concerning because such errors may cause high-risk cases to receive insufficient attention.

### 14.3 Computational Limitations

Model training was performed using CPU-based computation.

This increased training time and limited the computational resources available for experimenting with larger architectures and more extensive hyperparameter configurations.

### 14.4 Classification Trade-offs

The experiments demonstrate that improving overall accuracy does not necessarily improve the recall of every severity category.

For example, Weighted Cross-Entropy achieved the highest overall accuracy but did not outperform standard Cross-Entropy in Proliferative DR recall.

### 14.5 Clinical Validation

The system is an academic research and screening prototype.

Its predictions have not been established as a substitute for professional ophthalmological examination or clinically validated diagnosis.

---

## 15. Future Scope

The project provides several opportunities for further research and development.

**1. Improved High-Risk Detection**

Further experimentation with class weighting, focal-loss configurations, ordinal learning and other imbalance-handling techniques could improve detection of Severe and Proliferative DR.

**2. Larger and More Diverse Datasets**

Training with additional retinal datasets could improve generalization across different cameras, populations and image conditions.

**3. Explainable AI**

Grad-CAM and other explainable AI techniques could be incorporated to highlight the retinal regions that influence the model's predictions.

This would help researchers and medical professionals better understand model behaviour.

**4. Advanced Model Architectures**

Future experiments could investigate architectures such as EfficientNet, DenseNet and Vision Transformers.

**5. Image Quality Validation**

An image-quality checking module could identify blurred, poorly illuminated or unsuitable retinal images before model inference.

**6. Clinical Validation**

The model should undergo rigorous evaluation using independently collected clinical data and specialist assessments before any real-world medical deployment.

**7. Deployment and Scalability**

The screening workflow could be developed further into a scalable application for research institutions, healthcare facilities and assisted screening environments.

---

## 16. Disclaimer

This project is developed for academic, educational and research purposes.

It is an experimental deep-learning-based screening prototype and is not intended to replace professional medical advice, diagnosis or treatment.

The model's predictions may contain errors, including false negatives and incorrect severity classifications.

A prediction of No DR does not guarantee the absence of diabetic retinopathy.

Individuals should consult qualified eye-care professionals for proper examination and medical guidance.

---

## 17. Conclusion

The Diabetic Retinopathy Severity Screening project demonstrates the application of deep learning and transfer learning to multi-class medical image classification.

Using the APTOS 2019 dataset and a pretrained ResNet-18 architecture, four different loss-function approaches were implemented and evaluated.

The experiments demonstrated that Weighted Cross-Entropy achieved the highest overall test accuracy of 82.00%, with a weighted F1-score of 0.8155.

However, the comparison also revealed that high overall accuracy does not necessarily translate into reliable detection across every disease severity category.

The findings highlight the importance of class imbalance, recall, model evaluation and application-specific decision-making when developing AI-assisted medical screening systems.

Ultimately, the project provides an experimental foundation for further research into more accurate, interpretable and reliable automated diabetic retinopathy screening solutions.

---

**Project:** Diabetic Retinopathy Severity Screening Using Deep Learning

**Dataset:** APTOS 2019 Blindness Detection

**Primary Architecture:** ResNet-18

**Framework:** PyTorch

**Classification:** Five-class Diabetic Retinopathy Severity Detection

**Selected Experimental Model:** ResNet-18 with Weighted Cross-Entropy Loss

**Best Recorded Test Accuracy:** 82.00%
