# Home Insurance Premium Prediction System

A machine learning-powered web application for predicting home insurance premiums using address-derived property and risk features.

## Table of Contents
- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Project Structure](#project-structure)
- [Key Features](#key-features)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset Overview](#dataset-overview)
- [Model Performance](#model-performance)
- [Technology Stack](#technology-stack)
- [Future Enhancements](#future-enhancements)

## Overview

This project provides an end-to-end predictive regression model that automates home insurance premium estimation. Insurance companies currently rely on static tables or manual assessment, which is inefficient and error-prone. This system predicts accurate premiums based on multiple risk factors including:

- Geographic location (latitude, longitude)
- Property characteristics (size, age, construction type)
- Environmental exposure (flood risk, distance to water)
- Neighborhood safety (crime rate, fire station proximity)
- Socioeconomic factors (median income)

## Problem Statement

Insurance companies face challenges in determining accurate home insurance premiums due to:
- Incomplete risk assessment
- Manual evaluation processes
- Underpricing/overpricing issues
- Loss of revenue due to inefficiency

**Solution:** Build an automated ML regression model that predicts premiums accurately and consistently.

## Objectives

✓ Develop a predictive model estimating home insurance premiums accurately  
✓ Extract meaningful features from property addresses  
✓ Reduce manual dependency and improve prediction consistency  
✓ Analyze influential factors using explainable AI (SHAP)  
✓ Prepare the model for deployment as an API service  

## Project Structure

```
Insurance_Home/
├── config.py                          # Configuration file with paths and settings
├── interface.py                       # Flask web server
├── Project_app/
│   ├── __init__.py
│   ├── utils.py                      # Core prediction logic
│   ├── Address_based_insurance.ipynb # Model training notebook
│   ├── home_ins.csv                  # Training dataset (~10,000 records)
│   ├── Linear_Model.pkl              # Trained ML model
│   └── project_data.json             # Feature metadata
├── templates/
│   ├── index2.html                   # Main web interface
│   ├── index.html
│   └── index1.html
├── static/                           # CSS, JavaScript, and images
├── .gitignore
└── README.md
```

## Key Features

### 1. **Web Interface**
- User-friendly form to input property details
- Real-time premium predictions
- Visual representation of results

### 2. **ML Model**
- **Final Model:** XGBoost (R² = 0.90)
- Compared alternatives: Linear Regression (0.71), Random Forest (0.86)
- Hyperparameter tuned for optimal performance

### 3. **Explainability**
- SHAP analysis to identify key premium drivers
- Top predictors: flood risk, property size, building type

### 4. **REST API**
- Flask-based API endpoint (`/predict_premium`)
- JSON request/response format
- Easy integration with external systems

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Step 1: Clone the Repository
```bash
git clone https://github.com/SwaroopThool/SwaroopThool-Predictive_modeling_for_home_insurance_premiums.git
cd Insurance_Home
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate  # On Windows
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Key Dependencies:**
- Flask
- scikit-learn
- pandas
- numpy
- xgboost
- shap
- pickle

## Usage

### Running the Web Application

```bash
python interface.py
```

The application will start on `http://localhost:5005`

### API Endpoint

**POST** `/predict_premium`

**Request Body:**
```json
{
  "property_age": 15,
  "sqft": 2500,
  "construction_type": "brick",
  "flood_risk_index": 3.5,
  "crime_rate": 2.1,
  "median_income": 85000,
  "distance_to_water": 500,
  "fire_station_distance": 2.5
}
```

**Response:**
```json
{
  "prediction": "152450.75",
  "probability": null
}
```

## Dataset Overview

The project uses ~10,000 property records with the following features:

| Feature | Type | Description |
|---------|------|-------------|
| address | categorical | Property address |
| latitude | numerical | Geographic latitude |
| longitude | numerical | Geographic longitude |
| year_built | numerical | Construction year |
| sqft | numerical | Property size in square feet |
| construction_type | categorical | Material (brick, wood, etc.) |
| distance_to_water | numerical | Distance from water bodies (km) |
| flood_risk_index | numerical | Flood risk score |
| crime_rate | numerical | Neighborhood crime rate |
| median_income | numerical | Area median income ($) |
| fire_station_distance | numerical | Distance to fire station (km) |
| **premium** | numerical | **Target variable** |

## Model Performance

### Evaluation Metrics
- **MAE (Mean Absolute Error):** $3,400
- **RMSE (Root Mean Square Error):** $5,400
- **R² Score:** 0.90

### Model Development Workflow
1. Data collection and cleaning
2. Feature engineering and transformation
3. Exploratory Data Analysis (EDA)
4. Model training (XGBoost, Random Forest)
5. Hyperparameter tuning
6. Evaluation on test set
7. SHAP explainability analysis

### Data Preparation
- Handled missing values
- Applied StandardScaler for numerical features
- OneHotEncoder for categorical variables
- Derived features: property age, log of sqft, flood risk transformations
- Log-transformed target variable for normality

### Key Insights from EDA
- Premiums increase with property size
- Wooden houses have higher premiums (fire risk)
- Negative correlation with median income
- Flood risk is a major cost driver

## Technology Stack

| Category | Technology |
|----------|-----------|
| **Backend** | Flask, Python |
| **ML/Data** | scikit-learn, XGBoost, pandas, numpy |
| **Explainability** | SHAP |
| **Frontend** | HTML, CSS, JavaScript |
| **Model Storage** | joblib (pickle) |
| **Deployment** | Ready for Docker, AWS/Azure |

## Future Enhancements

- Integrate real-time APIs (Google Maps, FEMA)
- Temporal and seasonal modeling
- Uncertainty estimation with confidence intervals
- Deep learning models (neural networks)
- Graph Neural Networks (GNN) for spatial features
- Interactive dashboard for premium risk visualization
- Real-time model monitoring and retraining

## Challenges Solved

1. **Missing Address Data** → Cleaned & geocoded
2. **API Rate Limits** → Implemented caching
3. **Imbalanced Data** → Applied stratified sampling
4. **Spatial Leakage** → Used spatial cross-validation
5. **Privacy Concerns** → Removed direct PII, stored only derived features