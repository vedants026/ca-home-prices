# California Home Price Predictor

A complete machine learning pipeline that predicts median house values in California based on demographic and geographical data. Built with Scikit-Learn, this project handles everything from stratified data splitting and custom feature engineering to hyperparameter tuning with a Random Forest Regressor and visual analysis of the model's performance.

## Features
* **End-to-End ML Pipeline:** Automates missing value imputation, standard scaling, and one-hot encoding using Scikit-Learn's `ColumnTransformer`.
* **Advanced Preprocessing:** Employs stratified shuffling based on median income categories to ensure representative test sets, alongside custom feature generation (e.g., bedrooms per room, population per household).
* **Hyperparameter Tuning:** Automatically finds the optimal model configuration using `GridSearchCV` on a Random Forest Regressor.
* **Visual Analysis:** Includes a dedicated analysis script to plot residual distributions, error scatter plots, and an accuracy margin curve using Matplotlib and Seaborn.

## Tech Stack
* **Language:** [Python 3](https://www.python.org/)
* **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/)
* **Data Manipulation:** [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
* **Data Visualization:** [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)

## Prerequisites
Before you begin, ensure you have the following installed on your machine:
* **Python 3.x:** Download and install from [python.org](https://www.python.org/downloads/).
* **Dataset:** You must have the standard California Housing dataset named `housing.csv` (obtained from kaggle) in the root directory of the project for the script to run.

## Installation & Setup
Follow these steps to get the project running on your local machine:

1. **Clone the repository:** Download the project files to your computer using Git.
2. **Navigate to the directory:** Change your terminal's current directory to the newly cloned project folder.
3. **Create a virtual environment (Recommended):** This keeps the project's dependencies isolated from your system's global Python packages.
4. **Activate the environment:** Turn on the virtual environment so that packages are installed locally. *(Note: The command differs slightly for Windows).*
5. **Install dependencies:** Use `pip` to install the required data science libraries.

## Directory structure
<pre>
ca-home-prices/
  │
  ├── analysis.py
  ├── data_preprocessing.py
  ├── feature_engineering.py
  ├── main.py
  ├── train_model.py
  ├── housing.csv
  └── README.md
</pre>
