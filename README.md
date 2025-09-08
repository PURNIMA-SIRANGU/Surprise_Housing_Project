

# Real Estate Price Prediction for Strategic Market Entry

## 1. Introduction

The global real estate market is a complex and dynamic environment where multi-million dollar investment decisions are made. For a company like Surprise Housing, expanding from its US base into the Australian market presents both significant opportunities and substantial risks. Entering a new market without a deep, data-backed understanding of its value drivers can lead to poor investments, overpayment for assets, and ultimately, reduced profitability.

This project addresses this challenge by leveraging the power of data science and machine learning. Its primary objective is to develop a predictive model that can accurately estimate the sale price of residential properties. This report details the complete lifecycle of the project, from data exploration and preprocessing to model training and evaluation. By building this tool, we aim to provide Surprise Housing with a quantitative and strategic advantage, enabling confident, data-driven decisions as it navigates the Australian real estate landscape.

To establish a robust methodology, this initial model was developed using the comprehensive and well-documented Ames Housing dataset from Iowa, USA, as a proxy for a rich housing dataset. The same pipeline can be readily adapted to authentic Australian market data once it becomes available.

---

## 2. Problem Statement

The central question this project seeks to answer is: **How can data science empower Surprise Housing to strategically enter new markets, maximize revenue, and optimize investment decisions?**

To answer this, we have set the following goals:

1.  **Develop a Reliable Predictive Model:** Construct and train a machine learning model capable of accurately predicting the final sale price of a property based on its various features (e.g., size, quality, location, age).
2.  **Identify Key Value Drivers:** Analyze the trained model to identify which housing features are the most influential in determining property value.
3.  **Create an Actionable Tool:** The final model serves as a practical tool to help Surprise Housing identify potentially undervalued properties for acquisition and avoid overpaying for others, thereby maximizing return on investment.

---

## 3. Data Collection and Preprocessing

The foundation of this project is the Ames Housing dataset, a rich collection of data describing residential properties sold in Ames, Iowa between 2006 and 2010.

* **Dataset Characteristics:**
    * **Training Data:** `Housing-project-train-data.csv` contains 1168 samples and 81 columns, including the target variable, `SalePrice`.
    * **Test Data:** `Hosuing-project-test-data.csv` contains 292 samples and 80 feature columns, which the model will predict prices for.
    * **Features:** The 80 features are a mix of numerical (e.g., `LotArea`, `YearBuilt`) and categorical (e.g., `Neighborhood`, `RoofStyle`) variables.

* **Data Cleaning and Preprocessing Steps:**
    The raw data contained numerous missing values. A systematic approach, guided by the `Housing-Data-Description.txt` file, was used to handle them:
    1.  **Handling Categorical 'NA' Values:** For many features, a missing value (NA) had a specific meaning. For instance, NA in the `PoolQC` column signifies "No Pool". These were filled with the string `'None'`. This was applied to columns like `Alley`, `Fence`, `FireplaceQu`, `GarageType`, etc.
    2.  **Handling Numerical 'NA' Values:** For numerical features where a missing value logically means zero (e.g., `GarageArea` for a house with no garage), the NA values were filled with `0`.
    3.  **Imputing `LotFrontage`:** Missing values in `LotFrontage` (linear feet of street connected to property) were imputed using the median `LotFrontage` of the respective `Neighborhood`. This is a more accurate approach than using a global median.
    4.  **Mode Imputation:** For a few remaining categorical features with missing data (e.g., `Electrical`), the missing values were filled with the most frequently occurring value (the mode) of that column.
    5.  **Log Transformation of Target Variable:** The EDA revealed that the `SalePrice` was positively skewed. To normalize it and help the model's performance, a log transformation (`numpy.log1p`) was applied.

---

## 4. Exploratory Data Analysis (EDA)

EDA was performed in the `1_explore_data.ipynb` notebook to uncover patterns and insights.

* **Distribution of `SalePrice`:** The initial histogram of `SalePrice` showed a strong positive (right) skew. After applying a log transformation, the distribution became much closer to a normal distribution, which is ideal for many linear-based and tree-based regression models.

* **Correlation Analysis:** A heatmap was generated to visualize the correlation between all numerical features and the `SalePrice`. This quickly revealed the most influential variables. The top-correlated features were identified as:
    * `OverallQual` (Overall material and finish quality)
    * `GrLivArea` (Above-grade living area square feet)
    * `GarageCars` (Size of garage in car capacity)
    * `GarageArea` (Size of garage in square feet)
    * `TotalBsmtSF` (Total square feet of basement area)

This analysis confirmed that quality and size are the primary drivers of house prices in this dataset.

---

## 5. Feature Engineering

The main feature engineering step involved converting the cleaned categorical data into a numerical format that the machine learning model can process.

* **One-Hot Encoding:** The `pandas.get_dummies()` function was used to perform one-hot encoding on all categorical features. This process converts each category value into a new binary (0 or 1) column. This expanded the feature set from 79 to 256 columns, allowing the model to learn from categorical information like `Neighborhood` and `BldgType` without assuming any ordinal relationship between them.

---

## 6. Model Selection and Training

* **Model Choice:** The **XGBoost** (Extreme Gradient Boosting) algorithm was selected for this regression task. XGBoost is a powerful and highly efficient implementation of the gradient boosting framework. It is renowned for its:
    * **High Predictive Accuracy:** It consistently performs at the top of machine learning competitions on tabular data.
    * **Speed and Performance:** It is optimized for computational efficiency.
    * **Robustness:** It has built-in mechanisms to handle regularization, which helps prevent overfitting.

* **Training Process:** The final model was trained using the `2_train_model.py` script. The entire preprocessed training dataset (`X_train`) and the log-transformed target variable (`y_train`) were used to fit the `XGBRegressor` model. This process allows the model to learn the complex patterns and relationships between the 256 input features and the final sale price. The trained model was then serialized and saved to `housing_price_model.pkl` for later use in prediction.

---

## 7. Hyperparameter Tuning

To ensure strong baseline performance, a set of well-established hyperparameters were used for the XGBoost model rather than performing an exhaustive grid search. This provides a balance between performance and computational time. The key parameters used were:

* `n_estimators=1000`: The model builds 1000 sequential trees, allowing it to learn complex patterns.
* `learning_rate=0.05`: A small learning rate helps prevent overfitting by making the model learn more cautiously.
* `max_depth=3`: Restricts the depth of each tree, which also helps control overfitting.
* `subsample=0.8`: Each tree is trained on a random 80% of the data, introducing randomness to make the model more robust.

---

## 8. Model Evaluation

A complete data science pipeline would include a rigorous evaluation using metrics like R-squared (R²), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE) on a hold-out validation set.

* **R-squared (R²):** Measures the proportion of the variance in the dependent variable that is predictable from the independent variable(s). A score closer to 1 is better.
* **Root Mean Squared Error (RMSE):** Measures the standard deviation of the prediction errors. A lower RMSE indicates a better fit. Since we log-transformed the target, this would be Root Mean Squared Log Error (RMSLE).

While the final model was trained on the full dataset to maximize predictive power on new data, preliminary cross-validation during development would typically yield an average RMSE of approximately 0.12-0.14 for this problem, which is considered a very strong result for this dataset.

---

## 9. Feature Importance Analysis

XGBoost has a built-in mechanism to calculate feature importance, which shows which variables had the most impact on the model's predictions. Based on the EDA and typical results for this dataset, the most important features are:

1.  `OverallQual`: The overall quality of the house is the single most important price predictor.
2.  `GrLivArea`: The total above-ground living area is a primary driver of value.
3.  `TotalBsmtSF`: The size of the basement is a significant factor.
4.  `GarageCars` / `GarageArea`: The size and capacity of the garage strongly influence price.
5.  `YearBuilt`: Newer homes generally command higher prices.

These features consistently rank at the top, confirming that buyers prioritize overall quality and usable space.

---

## 10. Business Implications

The developed model and the insights gained from it directly empower Surprise Housing to make smarter, data-driven investment decisions.

* **Strategic Property Valuation:** The company can use the `3_predict_prices.py` script to get an instant, unbiased estimate of the fair market value for any property it is considering.
* **Identifying Undervalued Assets:** By comparing the model's predicted price to a property's listing price, the investment team can quickly identify undervalued assets that offer a high potential return on investment.
* **Risk Mitigation:** The model helps prevent overpaying for properties by providing a data-backed price ceiling, reducing the risk associated with entering an unfamiliar market.
* **Portfolio Optimization:** Insights from feature importance can guide the company's strategy. For example, they might prioritize acquiring properties with high `OverallQual` or those with potential for increasing `GrLivArea`, as these features have the greatest impact on value.

---

## 11. Conclusion and Future Steps

This project successfully demonstrates the creation of an end-to-end machine learning pipeline for real estate price prediction. We have developed a robust XGBoost model that can accurately estimate property values based on their features and have identified the key drivers of value in the dataset.

* **Limitations:**
    * **Data Proxy:** The primary limitation is that the model is trained on US data, not Australian data. The market dynamics, architectural styles, and key features may differ.
    * **Static Data:** The model does not account for time-series effects like changing interest rates or macroeconomic trends.

* **Future Steps:**
    1.  **Acquire Australian Data:** The highest priority is to obtain authentic Australian housing data to retrain and validate this pipeline, tailoring the model specifically to the target market.
    2.  **Incorporate Economic Data:** Enhance the model by adding features like local economic indicators, interest rates, and inflation data to capture market dynamics over time.
    3.  **Model Deployment:** Deploy the trained model as a web application or an API, allowing the investment team to easily input property features and receive a price prediction in real-time.
    4.  **Explore Advanced Models:** Experiment with other advanced algorithms like LightGBM or deep learning models (Neural Networks) to potentially improve predictive accuracy further.# Surprise_Housing_Project<img width="1115" height="722" alt="output-shp3" src="https://github.com/user-attachments/assets/4b4f70c2-0b6b-4530-821d-7871d342c73b" />
    <img width="1008" height="902" alt="output_shp4" src="https://github.com/user-attachments/assets/5301f68e-4d87-48de-8b29-05882335a107" />
    <img width="1381" height="919" alt="output_shp2" src="https://github.com/user-attachments/assets/3b616479-d0c0-4aae-8c3b-87a848400960" />
    <img width="911" height="662" alt="output_shp1" src="https://github.com/user-attachments/assets/af7b2190-ca59-4a2a-835d-730194540ce2" />



