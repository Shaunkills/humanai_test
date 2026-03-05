# Art Style Classification, Outlier Detection, and Similarity Analysis

This project builds a deep learning pipeline to analyze artworks from the WikiArt dataset.  
The system performs three main tasks:

1. Art Style Classification
2. Outlier Detection within styles
3. Artwork Similarity Analysis using learned embeddings

The model learns visual representations of paintings using a convolutional neural network and uses those representations for classification, anomaly detection, and similarity retrieval.


# Dataset

The dataset used in this project is WikiArt dataset.
The WikiArt dataset (~24GB) is not included in this repository due to size limitations.

Users can download it from:
https://github.com/cs-chan/ArtGAN/blob/master/WikiArt%20Dataset/README.md

Dataset details:

- Total images used: ~36,000
- Number of styles: 13
- Example styles:
  - Abstract Expressionism
  - Action Painting
  - Analytical Cubism
  - Baroque
  - Color Field Painting
  - Fauvism
  - High Renaissance
  - Impressionism
  - Naive Art / Primitivism
  - New Realism
  - Pop Art
  - Realism
  - Synthetic Cubism

Images are organized by style and loaded using PyTorch ImageFolder.


# Task 1 — Art Style Classification and Outlier Detection

# Objective

Train a deep learning model to classify paintings into different artistic styles and identify paintings that visually deviate from their assigned style.


# Model Architecture

The model uses EfficientNet-B0 as the convolutional backbone.

Pipeline:

Image  
↓  
EfficientNet-B0 Feature Extractor  
↓  
Global Average Pooling  
↓  
Fully Connected Layer  
↓  
Softmax Output (13 classes)

Training strategy:

1. Freeze EfficientNet backbone and train the classifier head.
2. Unfreeze the final EfficientNet block for fine-tuning.


# Training Configuration

- Optimizer: Adam
- Learning Rate: 1e-4 (during fine-tuning)
- Batch Size: 64
- Epochs: 5
- Image Size: 224 × 224

# Evaluation Metrics

# Accuracy
Measures the overall percentage of correctly classified paintings.

# Macro F1 Score
Accounts for class imbalance by giving equal importance to all styles.

# Precision and Recall
Evaluated per class to understand class-specific performance.

# Confusion Matrix
Visualizes which art styles are most frequently confused by the model.

# Model Performance

Final evaluation results:

Validation Accuracy ≈ 70%  
Macro F1 Score ≈ 0.60

The model performs well on visually distinctive styles such as:

- Analytical Cubism
- Color Field Painting
- Impressionism

Lower performance occurs on visually overlapping styles such as:

- New Realism
- Action Painting

# Outlier Detection

The project also identifies paintings that do not visually fit well within their assigned style.

# Feature Embeddings

The CNN backbone is used as a feature extractor, generating a 1280-dimensional embedding for each painting.

These embeddings capture visual characteristics such as:

- brush strokes
- color palette
- texture
- composition


# Outlier Detection Method

Outliers are detected using distance from class centroid.

Procedure:

1. Extract embeddings for all validation images.
2. Compute the centroid (mean embedding) for each style.
3. Measure cosine distance between each painting and its style centroid.
4. Paintings with the largest distances are identified as outliers.


# Types of Outliers

# Normal Outliers
Paintings correctly classified but far from the class centroid.

These represent unusual or rare variations within a style.

# Misclassified Outliers
Paintings far from the centroid and incorrectly classified.

These may indicate:

- stylistic overlap
- ambiguous artworks
- potential labeling inconsistencies

Each outlier visualization displays:

- True style
- Predicted style
- Distance from centroid
- Outlier type

# Conclusion

The model learns visual representations of paintings using a convolutional neural network and uses those representations for classification, anomaly detection, and similarity retrieval.

# Task 2  
# Artwork Similarity Search using Deep Learning

# Overview

This project builds an image similarity system for artworks using deep learning.  
Given a query painting, the system retrieves visually similar artworks from the dataset.

The goal is to find paintings that share similar visual patterns such as composition, texture, structure, or pose.

The system uses the National Gallery of Art (NGA) Open Dataset and deep learning feature embeddings extracted using a pretrained CNN model.

Dataset Source  
https://github.com/NationalGalleryOfArt/opendata


# Dataset

The following NGA dataset files were used:

- objects.csv → artwork metadata
- constituents.csv → artist information
- object_constituents.csv → mapping between artworks and artists
- published_images.csv → artwork image URLs

From these files the following information was extracted:

- objectid
- title
- classification
- iiifurl

Since the dataset is very large, a subset of 500 images was sampled for experimentation.

Images were downloaded using the NGA IIIF image service and stored locally.


# Methodology

The similarity system follows these steps.

# 1. Data Preparation

Metadata tables were merged to obtain artwork information including title, classification, and image URL.

Images were downloaded and stored locally for feature extraction.

# 2. Feature Extraction

A pretrained ResNet50 model was used to extract visual embeddings from each artwork image.

Each image is converted into a 2048-dimensional feature vector that captures visual information such as:

- shapes
- textures
- edges
- visual composition

These embeddings represent the visual characteristics of each artwork.


# 3. Feature Normalization

The embeddings are normalized before similarity computation.  
This ensures that similarity comparisons are consistent and independent of vector magnitude.


# 4. Similarity Computation

Similarity between images is calculated using cosine similarity.

For a given query artwork:

1. Its embedding is compared with all other embeddings
2. Similarity scores are calculated
3. Images are ranked based on similarity
4. The top most similar artworks are returned


# 5. Image Retrieval

Given a query image, the system retrieves the Top-K most similar artworks.

The notebook visualizes:

- the query image
- the retrieved similar images
- ranking position
- artwork title
- artwork classification
- similarity score

This allows visual inspection of how well the retrieval system works.


# Evaluation

To evaluate retrieval performance, the metric Precision@K was used.

Precision@K measures how many retrieved images are relevant among the top K results.

In this project, a retrieved artwork is considered relevant if it shares the same classification as the query artwork.

Evaluation was performed on 100 randomly selected query images.

Results obtained:

- Precision@5 ≈ 0.27

This means roughly 27% of the retrieved artworks share the same classification as the query image.

Since the model uses a generic pretrained CNN without fine-tuning, this performance is expected for a mixed artwork dataset.


# Visualization

The notebook provides visual outputs showing:

- query artwork
- top similar artworks
- ranking number
- artwork title
- artwork classification
- similarity score

This helps qualitatively evaluate the similarity retrieval results.


# Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- PIL
- tqdm

Deep learning backbone:

ResNet50 (pretrained on ImageNet)

# Limitations

Some limitations of the current approach include:

- The model was not fine-tuned on artwork datasets
- The dataset contains mixed artwork categories
- Classification was used only for evaluation, not for training


## Future Improvements

Possible improvements include:

- Fine-tuning the CNN on art datasets
- Using CLIP embeddings for stronger semantic similarity
- Evaluating only painting categories for better comparison
- Using additional retrieval metrics such as Recall@K or Mean Average Precision


## Conclusion

This project demonstrates how deep learning feature embeddings can be used to build a content-based image retrieval system for artworks.

Using pretrained CNN features and cosine similarity, the system successfully retrieves visually similar artworks from a large art dataset.