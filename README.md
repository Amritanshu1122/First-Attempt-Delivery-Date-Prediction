# First Attempt Delivery Date Prediction

## Project Overview

An end-to-end machine learning pipeline designed to predict the first delivery attempt date of shipments using historical shipment information, courier performance and tracking events.

The project focuses on improving delivery date estimation through data preprocessing, exploratory data analysis, feature engineering and predictive modelling.

## Project Objectives

- Predict the first delivery attempt date of shipments.
- Analyse courier performance and delivery patterns.
- Identify and resolve data quality issues.
- Process and consolidate multiple tracking data sources.
- Evaluate and improve prediction accuracy.

## Key Features

- Data cleaning and validation
- Duplicate detection and removal
- API response parsing
- Webhook event processing
- Tracking event consolidation
- Missing timestamp recovery
- Shipment chronology validation
- Exploratory data analysis
- Feature engineering
- Machine learning model development
- Model calibration and evaluation
- Final delivery date prediction

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data processing and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Joblib | Model serialization |
| Git and GitHub | Version control |

## Machine Learning Models

The project implements and evaluates multiple predictive approaches, including:

- Statistical baseline models
- Ridge Regression
- Gradient Boosting Regressor
- Calibrated prediction models

## Project Workflow

1. Data inspection and quality assessment
2. Data cleaning and standardization
3. API and webhook processing
4. Tracking data integration
5. Timestamp recovery and validation
6. Exploratory data analysis
7. Feature engineering
8. Model training and evaluation
9. Model calibration
10. Final prediction generation

## Project Structure

```text
First-Attempt-Delivery-Date-Prediction/
├── 01_data_inspection.py
├── 02*.py    # Data cleaning and validation
├── 03*.py    # API processing
├── 04*.py    # Webhook processing
├── 05*.py    # Tracking data integration
├── 06*.py    # Date recovery and validation
├── 07*.py    # Target preparation
├── 08*.py    # Exploratory data analysis
├── 09*.py    # Feature engineering and modelling
├── 10_generate_final_predictions.py
├── 11_export_final_deliverables.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Amritanshu1122/First-Attempt-Delivery-Date-Prediction.git
cd First-Attempt-Delivery-Date-Prediction
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Once compatible input datasets are available, execute the pipeline:

```bash
python main.py
```

## Data Availability

Input datasets and generated outputs are not included in this repository. Compatible public or synthetic datasets are required to execute the complete pipeline.

## Business Applications

- Logistics and supply chain analytics
- Estimated delivery date prediction
- Courier performance evaluation
- Operational efficiency improvement
- Customer delivery experience optimization
- Data-driven logistics decision-making

## Skills Demonstrated

- Python programming
- Data analytics
- Data preprocessing
- Exploratory data analysis
- Machine learning
- Feature engineering
- API data processing
- Predictive modelling
- Business problem-solving

## Project Background

Originally developed as part of a technical assessment focused on logistics analytics and delivery date estimation.

## Author

**Amritanshu Mishra**

[GitHub Profile](https://github.com/Amritanshu1122)
