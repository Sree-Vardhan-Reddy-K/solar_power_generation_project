# Solar Power Generation Analysis

This project analyzes a solar power generation dataset to explore patterns, correlations, and factors affecting energy output. It includes data cleaning, exploratory data analysis (EDA), and statistical insights generated using Python.

## Key Steps
- Loaded and inspected dataset (`info`, `describe`, missing values, duplicates)
- Cleaned data by removing nulls and outliers
- Conducted univariate and bivariate analysis using boxplots, scatterplots, and pairplots
- Examined correlations between environmental variables and power generation

## Tech Stack
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Streamlit

## EDA Highlights
- Distribution and spread of features visualized through boxplots
- Relationship patterns analyzed through scatterplots
- Pairplot used to observe multi-variable interactions
- Summary statistics used to understand central tendency and variation

## Model Training Summary
- A Random Forest Regressor was trained to predict solar power output. The data was cleaned, scaled, and key features were selected based on EDA and correlations.

### Training & Tuning
The model was tuned using GridSearchCV with variations of:
- n_estimators
- max_depth
- min_samples_split / min_samples_leaf
- max_features

The best model configuration was saved as:
`rf_model.pkl`, `scaler.pkl`, and `model_config.pkl`.

### Final Performance
- MAE: 1157.8521
- RMSE: 2508.8578
- R² Score: 0.8933

The trained model was then deployed through the Streamlit app for interactive predictions.

## Streamlit App
A Streamlit-based web app is included for interactive solar power prediction using the pretrained Random Forest model.

### Features
- Loads pretrained model, scaler, and config.
- Shows compact model insights: feature importance, top features, tree depth distribution, and node counts.
- Single-row prediction through a user input form.
- Batch prediction via CSV upload, with downloadable results.
- Visual outputs: pie chart of user inputs and prediction distribution histogram.

## How to Run
1.Install dependencies:
pip install -r requirements.txt

2.Run the notebook:
jupyter notebook solarpower_project.ipynb

3.Run the streamlit app
```bash
streamlit run streamlitapp.py

Project Structure
├── solarpower_project.ipynb
├── streamlitapp.py
└── README.md
