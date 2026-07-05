import joblib
from sklearn.ensemble import RandomForestRegressor
from data_preprocessing import strat_shuffle_split
from data_preprocessing import further_processing
from feature_engineering import build_pipeline
from sklearn.model_selection import GridSearchCV

def train_model(df):
    MODEL_FILE = 'model.pkl'
    PIPELINE_FILE = 'pipeline.pkl'

    # 1. removing the hard coded values
    df = df[df['median_house_value'] < 500000].reset_index(drop=True)

    # 2. getting the train and test set after stratified shuffle split based on median income categories falling between the hard-coded bins
    # Returns train_set, test_set
    train_set, test_set = strat_shuffle_split(df)

    # 3. further processing the data. making the input csv file for testing data and separating features and labels from train data
    # Returns housing_labels, housing_features, numerical_attributes, categorical_attributes
    housing_labels, housing_features, num_attr, cat_attr = further_processing(train_set, test_set)

    # 4. making the final pipeline composing of the numerical and categorical pipelines
    # Returns main_pipeline
    pipeline = build_pipeline(num_attr, cat_attr)

    # 5. Fit and Transform
    housing_processed = pipeline.fit_transform(housing_features)

    # 6. Getting the model ready and fitting the data on the model
    param_grid = [
        {'n_estimators': [30, 100], 'max_features': [4, 6, 8]},
    ]

    forest_reg = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(forest_reg, param_grid, cv=5,
                            scoring='neg_root_mean_squared_error',
                            return_train_score=True)

    grid_search.fit(housing_processed, housing_labels)

    # Use the absolute best estimator found by GridSearch to save
    best_model = grid_search.best_estimator_

    joblib.dump(best_model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model trained successfully!")