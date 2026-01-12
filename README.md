# AI-Based Credit Card Fraud Detection System

This project implements an AI-based Credit Card Fraud Detection System using Machine Learning. The objective of the system is to identify fraudulent credit card transactions by learning patterns from historical transaction data. With the rapid growth of online and digital payment systems, fraud detection has become a critical challenge for financial institutions, making this project highly relevant and practical.

The system is built using Python and trained on the well-known Kaggle Credit Card Fraud Detection dataset. This dataset contains real-world anonymized transaction data where fraudulent transactions are extremely rare compared to normal transactions. Due to this heavy class imbalance, special care is taken during model training and evaluation.

The machine learning pipeline begins with data preprocessing, where the dataset is cleaned and prepared for training. Feature scaling is applied to the transaction amount using StandardScaler to ensure consistent input for the model. The dataset is then split into training and testing sets using stratified sampling to preserve the fraud-to-normal ratio.

A Random Forest Classifier is used as the primary machine learning model due to its robustness, ability to handle non-linear patterns, and strong performance on imbalanced datasets. The trained model predicts whether a transaction is fraudulent or legitimate and also provides a fraud probability score, which helps assess the level of risk associated with a transaction.

To make the system interactive and easy to demonstrate, the trained model is deployed as a web application using Gradio. The web interface allows users to input all required transaction features and receive real-time predictions, including fraud probability and risk level. The application is deployed on Hugging Face Spaces, making it accessible through a web browser without any local setup.

This project demonstrates an end-to-end machine learning workflow, including data preprocessing, model training, evaluation, deployment, and user interaction. It is suitable for internship projects, academic evaluations, and as a foundational prototype for real-world fraud detection systems.

## Technologies Used
- Python  
- Pandas, NumPy  
- Scikit-learn  
- Gradio  
- Hugging Face Spaces  

## Features
- Accurate fraud detection using Machine Learning  
- Real-time prediction with probability score  
- Web-based user interface  
- End-to-end deployable solution  

## Future Scope
The system can be extended by integrating real-time transaction streaming, advanced deep learning models, explainable AI techniques, and cloud-based scalable deployment.
