import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math
import time

# Thêm XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Install with: pip install xgboost")


class MLModelComparison:
    """
    Class để so sánh các thuật toán học máy khác nhau
    """

    def __init__(self):
        self.models = {}
        self.results = {}
        self.training_times = {}
        self.prediction_times = {}

        # Khởi tạo các models
        self._initialize_models()

    def _initialize_models(self):
        """
        Khởi tạo tất cả các models học máy
        """
        self.models = {
            'Random Forest': RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            ),

            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                min_samples_split=5,
                min_samples_leaf=2,
                subsample=0.8,
                random_state=42
            ),

            'Extra Trees': ExtraTreesRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            ),

            'Support Vector Regression': MultiOutputRegressor(
                SVR(
                    kernel='rbf',
                    C=100,
                    gamma='scale',
                    epsilon=0.1
                )
            ),

            'Linear Regression': LinearRegression(),

            'K-Nearest Neighbors': KNeighborsRegressor(
                n_neighbors=7,
                weights='distance',
                algorithm='auto',
                leaf_size=30,
                metric='euclidean'
            ),

            'Decision Tree': DecisionTreeRegressor(
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=42
            )
        }

        # Thêm XGBoost nếu có
        if XGBOOST_AVAILABLE:
            self.models['XGBoost'] = MultiOutputRegressor(
                xgb.XGBRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1
                )
            )

    def train_all_models(self, X_train, y_train):
        """
        Train tất cả các models

        Args:
            X_train: Training features
            y_train: Training targets
        """
        print("Training all ML models...")
        print("=" * 60)

        # Kiểm tra dữ liệu đầu vào
        if np.any(np.isnan(X_train)) or np.any(np.isnan(y_train)):
            raise ValueError("Input data contains NaN values")
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError(f"Mismatch in number of samples: X_train={X_train.shape[0]}, y_train={y_train.shape[0]}")

        for name, model in self.models.items():
            print(f"Training {name}...")
            start_time = time.time()

            try:
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                self.training_times[name] = training_time
                print(f"  ✓ Completed in {training_time:.2f} seconds")

            except Exception as e:
                print(f"  ✗ Error training {name}: {e}")
                self.training_times[name] = None

        print("=" * 60)

    def evaluate_all_models(self, X_test, y_test):
        """
        Đánh giá tất cả các models

        Args:
            X_test: Test features
            y_test: Test targets

        Returns:
            Dictionary chứa kết quả đánh giá
        """
        print("Evaluating all ML models...")
        print("=" * 60)

        # Kiểm tra dữ liệu đầu vào
        if np.any(np.isnan(X_test)) or np.any(np.isnan(y_test)):
            raise ValueError("Test data contains NaN values")
        if X_test.shape[0] != y_test.shape[0]:
            raise ValueError(f"Mismatch in number of samples: X_test={X_test.shape[0]}, y_test={y_test.shape[0]}")

        for name, model in self.models.items():
            if self.training_times.get(name) is None:
                print(f"Skipping evaluation for {name}: Model not trained successfully")
                continue

            try:
                # Prediction time
                start_time = time.time()
                predictions = model.predict(X_test)
                prediction_time = time.time() - start_time
                self.prediction_times[name] = prediction_time

                # Kiểm tra predictions
                if np.any(np.isnan(predictions)):
                    raise ValueError(f"Predictions for {name} contain NaN values")

                # Calculate metrics
                mse = mean_squared_error(y_test, predictions)
                rmse = math.sqrt(mse)
                mae = mean_absolute_error(y_test, predictions)

                # Calculate distance errors
                distances = np.sqrt(np.sum((predictions - y_test) ** 2, axis=1))
                mean_distance = np.mean(distances)

                # Calculate accuracy within thresholds
                accuracy_1 = np.mean(distances <= 1.0) * 100
                accuracy_2 = np.mean(distances <= 2.0) * 100
                accuracy_5 = np.mean(distances <= 5.0) * 100

                # Store results
                self.results[name] = {
                    'mse': mse,
                    'rmse': rmse,
                    'mae': mae,
                    'mean_distance': mean_distance,
                    'accuracy_1': accuracy_1,
                    'accuracy_2': accuracy_2,
                    'accuracy_5': accuracy_5,
                    'predictions': predictions,
                    'distances': distances,
                    'actual': y_test,  # Lưu y_test để đảm bảo tính nhất quán
                    'training_time': self.training_times[name],
                    'prediction_time': prediction_time
                }

                print(f"{name}:")
                print(f"  MSE: {mse:.6f}")
                print(f"  RMSE: {rmse:.4f}")
                print(f"  MAE: {mae:.4f}")
                print(f"  Mean Distance: {mean_distance:.4f}")
                print(f"  Accuracy ≤1.0: {accuracy_1:.1f}%")
                print(f"  Accuracy ≤2.0: {accuracy_2:.1f}%")
                print(f"  Training Time: {self.training_times[name]:.2f}s")
                print(f"  Prediction Time: {prediction_time:.4f}s")
                print()

            except Exception as e:
                print(f"Error evaluating {name}: {e}")
                self.results[name] = None

        print("=" * 60)
        return self.results

    def get_best_model(self, metric='rmse'):
        """
        Lấy model tốt nhất dựa trên metric

        Args:
            metric: Metric để so sánh ('mse', 'rmse', 'mae', 'mean_distance')

        Returns:
            Tuple (model_name, model, results)
        """
        if not self.results:
            return None, None, None

        valid_results = {name: res for name, res in self.results.items() if res is not None}
        if not valid_results:
            return None, None, None

        best_name = min(valid_results.keys(), key=lambda x: valid_results[x][metric])
        best_model = self.models[best_name]
        best_results = valid_results[best_name]

        return best_name, best_model, best_results

    def print_comparison_table(self):
        """
        In bảng so sánh các models
        """
        if not self.results:
            print("No results to compare!")
            return

        print("\n" + "=" * 120)
        print("MODEL COMPARISON TABLE")
        print("=" * 120)

        # Header
        print(
            f"{'Model':<20} {'MSE':<12} {'RMSE':<8} {'MAE':<8} {'Mean Dist':<10} {'Acc≤1.0':<8} {'Acc≤2.0':<8} {'Train Time':<12} {'Pred Time':<10}")
        print("-" * 120)

        # Sort by RMSE
        valid_results = {name: res for name, res in self.results.items() if res is not None}
        sorted_results = sorted(valid_results.items(), key=lambda x: x[1]['rmse'])

        for name, results in sorted_results:
            print(f"{name:<20} {results['mse']:<12.6f} {results['rmse']:<8.4f} "
                  f"{results['mae']:<8.4f} {results['mean_distance']:<10.4f} "
                  f"{results['accuracy_1']:<8.1f} {results['accuracy_2']:<8.1f} "
                  f"{results['training_time']:<12.2f} {results['prediction_time']:<10.4f}")

        print("=" * 120)

        # Best model
        best_name, _, best_results = self.get_best_model('rmse')
        if best_name:
            print(f"\n🏆 Best Model (by RMSE): {best_name}")
            print(f"   RMSE: {best_results['rmse']:.4f}")
            print(f"   Mean Distance: {best_results['mean_distance']:.4f}")
            print(f"   Accuracy ≤1.0: {best_results['accuracy_1']:.1f}%")
        print("=" * 120)

    def get_feature_importance(self, model_name, feature_names=None):
        """
        Lấy feature importance cho các models hỗ trợ

        Args:
            model_name: Tên model
            feature_names: Tên các features

        Returns:
            Dictionary chứa feature importance
        """
        if model_name not in self.models:
            return None

        model = self.models[model_name]

        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances = np.abs(model.coef_).mean(axis=0)
            elif hasattr(model, 'estimators_') and hasattr(model.estimators_[0], 'feature_importances_'):
                # For MultiOutputRegressor with XGBoost
                importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
            else:
                return None

            if feature_names is None:
                feature_names = [f'Feature_{i}' for i in range(len(importances))]

            importance_dict = dict(zip(feature_names, importances))
            return importance_dict

        except Exception as e:
            print(f"Error getting feature importance for {model_name}: {e}")
            return None

    def print_feature_importance(self, model_name, feature_names=None):
        """
        In feature importance
        """
        importance = self.get_feature_importance(model_name, feature_names)

        if importance is None:
            print(f"Feature importance not available for {model_name}")
            return

        print(f"\n📊 Feature Importance for {model_name}:")
        print("-" * 50)

        # Sort by importance
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)

        total_importance = sum(importance.values())

        for i, (feature, imp) in enumerate(sorted_importance):
            percentage = (imp / total_importance) * 100 if total_importance > 0 else 0
            bar = "█" * int(percentage / 5)  # Visual bar
            print(f"{i + 1}. {feature:<15}: {imp:.4f} ({percentage:5.1f}%) {bar}")

        print("-" * 50)

    def analyze_knn_performance(self, X_test, y_test):
        """
        Phân tích chi tiết hiệu suất của KNN
        """
        if 'K-Nearest Neighbors' not in self.models:
            return

        knn_model = self.models['K-Nearest Neighbors']

        print(f"\n🔍 KNN DETAILED ANALYSIS")
        print("-" * 50)

        # Test với các giá trị k khác nhau
        k_values = [3, 5, 7, 9, 11, 15]
        k_results = {}

        for k in k_values:
            temp_knn = KNeighborsRegressor(
                n_neighbors=k,
                weights='distance',
                algorithm='auto'
            )
            try:
                temp_knn.fit(self.models['K-Nearest Neighbors'].fit_X if hasattr(self.models['K-Nearest Neighbors'],
                                                                               'fit_X') else X_test[:100],
                             self.models['K-Nearest Neighbors'].fit_y if hasattr(self.models['K-Nearest Neighbors'],
                                                                               'fit_y') else y_test[:100])

                pred = temp_knn.predict(X_test[:50])  # Test trên subset nhỏ
                mse = mean_squared_error(y_test[:50], pred)
                rmse = math.sqrt(mse)
                k_results[k] = rmse
            except Exception as e:
                print(f"Error analyzing KNN with k={k}: {e}")
                k_results[k] = float('inf')

        print("K-value optimization:")
        for k, rmse in sorted(k_results.items(), key=lambda x: x[1]):
            print(f"  k={k:2d}: RMSE = {rmse:.4f}")

        best_k = min(k_results.keys(), key=lambda x: k_results[x])
        print(f"  → Best k: {best_k}")
        print("-" * 50)


def compare_with_ann(ann_results, ml_results):
    """
    So sánh kết quả ANN với các thuật toán ML khác

    Args:
        ann_results: Kết quả từ ANN model
        ml_results: Kết quả từ ML models
    """
    print("\n" + "=" * 90)
    print("🏁 FINAL COMPARISON: ANN vs TRADITIONAL ML ALGORITHMS")
    print("=" * 90)

    # Thêm ANN results vào comparison
    all_results = ml_results.copy()
    all_results['ANN (Neural Network)'] = {
        'mse': ann_results['mse'],
        'rmse': ann_results['rmse'],
        'mae': 0,  # ANN không có MAE
        'mean_distance': ann_results['mean_distance'],
        'accuracy_1': np.mean(ann_results['distances'] <= 1.0) * 100,
        'accuracy_2': np.mean(ann_results['distances'] <= 2.0) * 100,
        'accuracy_5': np.mean(ann_results['distances'] <= 5.0) * 100,
        'training_time': 0,  # Không track được từ MAML
        'prediction_time': 0
    }

    # Sort by RMSE
    valid_results = {name: res for name, res in all_results.items() if res is not None}
    sorted_results = sorted(valid_results.items(), key=lambda x: x[1]['rmse'])

    print(
        f"{'Rank':<5} {'Model':<25} {'RMSE':<10} {'Mean Dist':<12} {'Acc≤1.0':<10} {'Acc≤2.0':<10} {'Performance':<15}")
    print("-" * 90)

    for rank, (name, results) in enumerate(sorted_results, 1):
        if rank == 1:
            performance = "🥇 BEST"
        elif rank == 2:
            performance = "🥈 2nd"
        elif rank == 3:
            performance = "🥉 3rd"
        else:
            performance = f"#{rank}"

        print(f"{rank:<5} {name:<25} {results['rmse']:<10.4f} {results['mean_distance']:<12.4f} "
              f"{results['accuracy_1']:<10.1f} {results['accuracy_2']:<10.1f} {performance:<15}")

    print("=" * 90)

    # Find ANN rank
    ann_rank = next(i for i, (name, _) in enumerate(sorted_results, 1) if 'ANN' in name)

    if ann_rank == 1:
        print("🎉 ANN is the CHAMPION! Best performing model!")
    elif ann_rank <= 3:
        print(f"👍 ANN ranks #{ann_rank} - Excellent performance!")
    elif ann_rank <= 5:
        print(f"📊 ANN ranks #{ann_rank} - Good performance, consider hyperparameter tuning.")
    else:
        print(f"🔧 ANN ranks #{ann_rank} - Needs improvement. Try different architectures.")

    # Performance insights
    best_name = sorted_results[0][0]
    best_rmse = sorted_results[0][1]['rmse']
    ann_rmse = ann_results['rmse']

    if ann_rank > 1:
        improvement_needed = ((ann_rmse - best_rmse) / best_rmse) * 100
        print(f"💡 To match the best model ({best_name}), ANN needs {improvement_needed:.1f}% improvement")

    print("=" * 90)