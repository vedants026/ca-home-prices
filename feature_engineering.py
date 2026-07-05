from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def build_pipeline(num_attr, cat_attr):
    PIPELINE_FILE = 'pipeline.pkl'
    # Creating pipeline for numerical attributes
    num_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Creating pipeline for categorical attributes
    cat_pipeline = Pipeline([
        ("encoding", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Creating the main pipeline which calls num_pipeline and cat_pipeline
    main_pipeline = ColumnTransformer([
        ("num_transform", num_pipeline, num_attr),
        ("cat_transform", cat_pipeline, cat_attr)
    ])

    return main_pipeline