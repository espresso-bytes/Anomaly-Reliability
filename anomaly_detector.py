# anomaly_detector.py

import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# --- We will build this class to handle all data loading and splitting ---
class DataManager:
    """Handles data loading, validation, and splitting."""

    def __init__(self, input_path: str):
        """
        Initializes the DataManager.

        Args:
            input_path (str): Path to the input CSV file.
        """
        self.input_path = input_path

    def load_data(self) -> pd.DataFrame:
        """
        Loads data from the CSV file and sets the timestamp as the index.

        Returns:
            pd.DataFrame: Loaded data with a datetime index.
        """
        print("Loading data...")
        try:
            df = pd.read_csv(self.input_path)
            # The first column is assumed to be the timestamp
            timestamp_col = df.columns[0]
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])
            df.set_index(timestamp_col, inplace=True)
            print(f"Data loaded successfully with {len(df)} rows and {len(df.columns)} features.")
            return df
        except FileNotFoundError:
            print(f"Error: Input file not found at {self.input_path}")
            sys.exit(1)
        except Exception as e:
            print(f"Error parsing timestamp column. Please ensure the first column is a valid datetime format. Details: {e}")
            sys.exit(1)

    @staticmethod
    def split_data(df: pd.DataFrame, train_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits the dataframe into a training set (normal period) and the full set.

        Args:
            df (pd.DataFrame): The entire dataset.
            train_end (str): The timestamp string marking the end of the normal period.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]: A tuple containing the training data and the full data.
        """
        print("Splitting data into training and analysis periods...")
        train_df = df[:train_end]
        return train_df, df

# --- We will build this class to handle all model training and prediction ---
class AnomalyDetector:
    """Wraps the anomaly detection model and feature attribution logic."""

    def __init__(self, n_estimators: int = 100, contamination: float = 0.01, random_state: int = 42):
        """
        Initializes the AnomalyDetector.
        """
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.feature_stats = {}

    def train(self, X_train: pd.DataFrame):
        """
        Trains the Isolation Forest model and calculates stats for feature attribution.
        """
        print("Training anomaly detection model...")
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Store stats for feature attribution
        self.feature_stats['mean'] = self.scaler.mean_
        self.feature_stats['scale'] = self.scaler.scale_ # This is the standard deviation
        self.feature_stats['features'] = X_train.columns.tolist()

        # Train model
        self.model.fit(X_train_scaled)
        print("Model training complete.")

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts anomaly scores for the given data.
        """
        print("Calculating anomaly scores...")
        X_scaled = self.scaler.transform(X)
        # decision_function: lower scores are more anomalous. We invert it.
        scores = -self.model.decision_function(X_scaled)
        return scores

    def get_feature_contributions(self, X: pd.DataFrame) -> list[list[str]]:
        """

        Calculates the top contributing features for each data point's anomaly score.
        """
        print("Calculating feature contributions...")
        X_scaled = (X.values - self.feature_stats['mean']) / self.feature_stats['scale']

        # Contribution is the squared standardized distance from the normal mean
        contributions = np.square(X_scaled)

        feature_names = np.array(self.feature_stats['features'])
        top_features_list = []

        # Get sorted feature indices for each row
        sorted_indices = np.argsort(-contributions, axis=1)

        for i in range(len(X)):
            # Get the top 7 contributing features for the current row
            top_indices = sorted_indices[i, :7]
            top_features = feature_names[top_indices].tolist()
            top_features_list.append(top_features)

        return top_features_list

# --- We will build this class to run the whole process from start to finish ---
class AnomalyPipeline:
    """Orchestrates the entire anomaly detection process."""

    def __init__(self, input_path: str, output_path: str):
        self.input_path = input_path
        self.output_path = output_path
        self.data_manager = DataManager(input_path)
        self.model = AnomalyDetector()
        # This is the end date for the "normal" training data as per the problem.
        self.NORMAL_PERIOD_END = '2004-01-05 23:59:59'

    def run(self):
        """Executes the full pipeline from data loading to saving results."""
        # 1. Data Preprocessing & Splitting
        original_df = self.data_manager.load_data()
        train_df, full_df = self.data_manager.split_data(original_df, self.NORMAL_PERIOD_END)

        # 2. Model Training
        self.model.train(train_df)

        # 3. Anomaly Detection (Scoring)
        raw_scores = self.model.predict_scores(full_df)

        # 4. Score Scaling (0-100)
        print("Scaling scores to 0-100 range...")
        scaled_scores = np.array([percentileofscore(raw_scores, s, kind='rank') for s in raw_scores])

        # 5. Feature Attribution
        feature_contributions = self.model.get_feature_contributions(full_df)

        # 6. Output Generation
        print("Generating final output file...")
        output_df = original_df.copy()
        output_df['Abnormality_score'] = scaled_scores

        feature_cols = [f'top_feature_{i+1}' for i in range(7)]
        contrib_df = pd.DataFrame(feature_contributions, index=output_df.index, columns=feature_cols)

        output_df = pd.concat([output_df, contrib_df], axis=1)

        # 7. Save output
        try:
            output_df.to_csv(self.output_path)
            print(f"Process complete. Output saved to {self.output_path}")
        except Exception as e:
            print(f"Error saving output file: {e}")
            sys.exit(1)


# --- This is the main entry point that makes our script run from the command line ---
def main():
    """Main function to parse arguments and run the pipeline."""
    parser = argparse.ArgumentParser(
        description="Detect anomalies in multivariate time series data.",
        epilog="Example: python anomaly_detector.py TEP_Train_Test.csv output.csv"
    )
    parser.add_argument("input_csv", help="Path to the input CSV file.")
    parser.add_argument("output_csv", help="Path to save the output CSV file.")

    args = parser.parse_args()

    # We will uncomment and run the pipeline from here later
    pipeline = AnomalyPipeline(input_path=args.input_csv, output_path=args.output_csv)
    pipeline.run()
    print("Script skeleton is ready. We will build the pipeline logic next.")


if __name__ == "__main__":
    main()