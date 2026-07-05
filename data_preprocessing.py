from sklearn.model_selection import StratifiedShuffleSplit
import pandas as pd
import numpy as np

def strat_shuffle_split(df):
    df['income_cat'] = pd.cut(df['median_income'], bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf] ,labels=[1,2,3,4,5])

    stratsplit = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in stratsplit.split(df, df['income_cat']):
        strat_train_set = df.loc[train_index].drop('income_cat', axis=1)
        strat_test_set = df.loc[test_index].drop('income_cat', axis=1)
    
    return (strat_train_set, strat_test_set)

def further_processing(train_set, test_set):
    for dataset in (train_set, test_set):
        dataset['rooms_per_household'] = dataset['total_rooms'] / dataset['households']
        dataset['bedrooms_per_room'] = dataset['total_bedrooms'] / dataset['total_rooms']
        dataset['population_per_household'] = dataset['population'] / dataset['households']

    train_set_labels = train_set['median_house_value'].copy()
    train_set_features = train_set.drop('median_house_value', axis=1)

    num_attributes = train_set_features.drop('ocean_proximity', axis=1).columns.tolist()
    cat_attributes = ['ocean_proximity']

    test_set.to_csv('input.csv', index=False)

    return train_set_labels, train_set_features, num_attributes, cat_attributes