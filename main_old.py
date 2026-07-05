import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Loading the dataset
df = pd.read_csv('housing.csv')

# 2. Creating a Stratifies Shuffle Split Test Set
df['income_cat'] = pd.cut(df['median_income'], bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf] ,labels=[1,2,3,4,5])

stratsplit = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in stratsplit.split(df, df['income_cat']):
    strat_train_set = df.loc[train_index].drop('income_cat', axis=1)
    strat_test_set = df.loc[test_index].drop('income_cat', axis=1)

housing = strat_train_set.copy()

# 3. Separating labels and features from the training data
housing_labels = housing['median_house_value'].copy()
housing_features = housing.drop('median_house_value', axis=1)

# 4. Separating numerical and categorical attributes
num_attr = housing_features.drop('ocean_proximity', axis=1).columns.tolist()
cat_attr = ['ocean_proximity']

# 5A Creating pipeline for numerical attributes
num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 5B Creating pipeline for categorical attributes
cat_pipeline = Pipeline([
    ("encoding", OneHotEncoder(handle_unknown="ignore"))
])

# 5C Creating the main pipeline which calls num_pipeline and cat_pipeline
main_pipeline = ColumnTransformer([
    ("num_transform", num_pipeline, num_attr),
    ("cat_transform", cat_pipeline, cat_attr)
])

# 6. Final Data received after using the pipeline on the housing training data
housing_processed = main_pipeline.fit_transform(housing_features)

# ---------------------------------------------------------------------------------

# 7. Training the Model

# Lin_reg model
lin_reg = LinearRegression()
lin_reg.fit(housing_processed, housing_labels)
lin_preds = lin_reg.predict(housing_processed)

# getting the rmse value for predicting over the whole training data
# lin_rmse = root_mean_squared_error(housing_labels, lin_preds)
# print(lin_rmse)

# getting the rmse values for cross validating over the whole training data with 10 different packets
lin_rmses = -cross_val_score(lin_reg, housing_processed, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Linear Regression Model Values")
print(pd.Series(lin_rmses).describe())
# -----------------------------------------

# Decision Tree model
dtree_reg = DecisionTreeRegressor()
dtree_reg.fit(housing_processed, housing_labels)
dtree_preds = dtree_reg.predict(housing_processed)

# getting the rmse value for predicting over the whole training data
# dtree_rmse = root_mean_squared_error(housing_labels, dtree_preds)
# print(dtree_rmse)

# getting the rmse values for cross validating over the whole training data with 10 different packets
dtree_rmses = -cross_val_score(dtree_reg, housing_processed, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Decision Tree Regressor Model Values")
print(pd.Series(dtree_rmses).describe())
# ------------------------------------------

# Random Forest model
rforest_reg = RandomForestRegressor()
rforest_reg.fit(housing_processed, housing_labels)
rforest_preds = rforest_reg.predict(housing_processed)

# getting the rmse value for predicting over the whole training data
# rforest_rmse = root_mean_squared_error(housing_labels, rforest_preds)
# print(rforest_rmse)

# getting the rmse values for cross validating over the whole training data with 10 different packets
rforest_rmses = -cross_val_score(rforest_reg, housing_processed, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Random Forest Regressor Model Values")
print(pd.Series(rforest_rmses).describe())