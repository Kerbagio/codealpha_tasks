# CodeAlpha Data Science Internship

This repository contains my completed tasks for the CodeAlpha Data Science Internship. Each task is stored in its own folder with the code, dataset, README, and supporting charts.

## Tasks

### [Task 1: Iris Flower Classification](./Task1_CodeAlpha_IrisFlowerClassification)
Classifies iris flowers into three species using K-Nearest Neighbors based on petal and sepal measurements.

**Result:** 96.3% accuracy in cross-validation.

<img src="./Task1_CodeAlpha_IrisFlowerClassification/petal_scatter.png" width="560" alt="Petal length against petal width for the three iris species. Setosa stands apart; versicolor and virginica overlap slightly.">

### [Task 2: Unemployment Analysis in India](./Task2_CodeAlpha_UnemploymentAnalysis)
Cleans and analyzes unemployment data to measure the impact of the Covid-19 lockdown, including statistical significance testing and a recovery check.

**Result:** Unemployment rose from 9.40% to 20.19% during the Covid peak before falling to 8.03% by November 2020.

<img src="./Task2_CodeAlpha_UnemploymentAnalysis/trend_over_time.png" width="560" alt="India's unemployment rate by month, steady near 10% until March 2020, then above 23% in April and May 2020.">

### [Task 3: Car Price Prediction](./Task3_CodeAlpha_CarPricePrediction)
Predicts used-car resale prices using features such as present price, age, mileage, fuel type, transmission, and brand. Linear Regression is compared with Random Forest. A third of the listings in the dataset turned out to be motorcycles, so they were removed first.

**Result:** Random Forest averaged an R² score of 0.86 in cross-validation, with an average error of 0.93 lakhs.

<img src="./Task3_CodeAlpha_CarPricePrediction/model_comparison.png" width="560" alt="Cross-validated R2 scores: Linear Regression 0.82, Random Forest 0.86, with error bars showing how much they vary between splits.">

### [Task 4: Sales Prediction](./Task4_CodeAlpha_SalesPrediction)
Predicts product sales from advertising spend across TV, Radio, and Newspaper channels and tests the interaction between TV and Radio advertising.

**Result:** Random Forest averaged an R² score of 0.98 in cross-validation.

<img src="./Task4_CodeAlpha_SalesPrediction/sales_vs_channels.png" width="820" alt="Sales against advertising spend on TV, radio and newspaper. TV has the clearest relationship, newspaper almost none.">

## Tools and Libraries

- Python
- pandas
- matplotlib
- scikit-learn

## Author

[Kerbagio](https://github.com/Kerbagio)
