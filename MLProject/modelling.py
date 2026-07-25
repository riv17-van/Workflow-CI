import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import os

def load_data():
    data_path = "dataset_clean.csv"
    if not os.path.exists(data_path):
        # Fallback if running from root
        data_path = "../../preprocessing/titanic_preprocessing/dataset_clean.csv"
    df = pd.read_csv(data_path)
    X = df.drop(columns=['survived'])
    y = df['survived']
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_and_log():
    X_train, X_test, y_train, y_test = load_data()
    
    mlflow.sklearn.autolog()
    
    with mlflow.start_run(run_name="CI_Retraining_GradientBoosting"):
        model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        print("CI Model Accuracy:", accuracy_score(y_test, y_pred))

if __name__ == "__main__":
    train_and_log()
