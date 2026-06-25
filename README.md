# academic-ocr-character-recognition
Academic OCR system for handwritten English character recognition using Hu Moments, pixel-based features, and an enhanced KNN classifier.
# Academic OCR System

An end-to-end Academic OCR (Optical Character Recognition) system designed to detect, segment, and recognize handwritten English alphabet characters from images.

The project was developed as part of a Pattern Recognition course and focuses on applying classical feature extraction and machine learning techniques to handwritten character recognition.

<img width="1918" height="857" alt="Screenshot 2026-06-25 033246" src="https://github.com/user-attachments/assets/7dd46f01-57e0-4ac9-997e-f1cf8d14f2e8" />

## Project Overview

The system performs:

- Character detection
- Character segmentation
- Feature extraction
- Character classification
- Result visualization through a desktop GUI

A modern desktop interface was developed using Tkinter to allow users to upload images and interact with the recognition system.

## Features

- Handwritten English alphabet recognition
- Character segmentation pipeline
- Custom spatial layout analysis algorithm
- Enhanced KNN classifier
- Interactive Tkinter GUI
- Image preprocessing and feature extraction

## Feature Engineering

One of the primary goals of this project was to improve recognition performance through feature engineering.

The extracted features included:

- Pixel-based features
- Hu Moments shape descriptors

Combining geometric shape information with raw pixel representations helped provide richer input to the classifier and improved recognition capability compared to relying on a single feature type.

## Challenges

Handwritten character recognition is challenging because writing styles vary significantly between individuals.

Although the final recognition accuracy was not perfect, the project provided valuable practical experience in:

- Feature extraction
- Pattern recognition
- Image processing
- Classification algorithms
- OCR system design

## Technologies

- Python
- OpenCV
- NumPy
- Tkinter
- K-Nearest Neighbors (KNN)

## Course Context

This project was developed as part of a Pattern Recognition course and represents one of several projects completed throughout the course.
