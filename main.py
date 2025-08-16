import numpy as np
import os
import torch
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import load_all_data, prepare_maml_tasks, split_train_test
from model import ANN, SimpleANN
from maml_trainer import train_maml, predict, evaluate_model
from visualization import plot_test_results, print_detailed_statistics
from ml_models import MLModelComparison, compare_with_ann


def get_position_in_matrix(global_index):
    """
    Chuyển đổi global index thành vị trí trong ma trận 10x10 của P_rec_A1

    Args:
        global_index: Index trong toàn bộ dataset

    Returns:
        tuple: (row, col) trong ma trận 10x10 (0-indexed)
    """
    file_size = 10 * 10  # 100 điểm mỗi file
    index_in_file = global_index % file_size  # Vị trí trong file (giống nhau cho tất cả 4 file)

    # Chuyển đổi index trong file thành row, col trong ma trận 10x10
    row_in_matrix = index_in_file // 10
    col_in_matrix = index_in_file % 10

    return row_in_matrix, col_in_matrix


def plot_combined_test_results(ann_results, ml_results, test_coordinates_original, data_folder):
    """
    Vẽ biểu đồ so sánh vị trí thực tế và dự đoán cho ANN và các thuật toán ML trong một hàng ngang

    Args:
        ann_results: Dictionary chứa kết quả đánh giá của ANN
        ml_results: Dictionary chứa kết quả đánh giá của các thuật toán ML
        test_coordinates_original: Tọa độ thực tế của tập test (đã denormalized, numpy.ndarray)
        data_folder: Thư mục để lưu biểu đồ
    """
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))  # Layout 1x4, kích thước thu nhỏ
    model_names = ['ANN', 'Random Forest' , 'Linear Regression']
    all_results = [ann_results] + [ml_results.get(name) for name in model_names[1:]]

    for idx, (model_name, results) in enumerate(zip(model_names, all_results)):
        if results is None:
            print(f"No results for {model_name}, skipping visualization.")
            axes[idx].set_visible(False)
            continue

        predictions = results['predictions']
        actual = results.get('actual', test_coordinates_original)  # Sử dụng test_coordinates_original nếu actual không có

        # Vẽ scatter plot
        axes[idx].scatter(actual[:, 0], actual[:, 1], alpha=0.6, label='Actual positions',
                         color='blue', s=30, edgecolors='black', linewidth=0.5)
        axes[idx].scatter(predictions[:, 0], predictions[:, 1], alpha=0.6, label='Predicted positions',
                         color='red', s=30, edgecolors='black', linewidth=0.5)

        # Vẽ lines kết nối actual và predicted positions (chỉ một số điểm để tránh rối)
        n_lines = min(20, len(actual))
        for i in range(n_lines):
            axes[idx].plot([actual[i, 0], predictions[i, 0]],
                           [actual[i, 1], predictions[i, 1]],
                           'gray', alpha=0.3, linewidth=0.6)

        axes[idx].set_xlabel('X', fontsize=10)
        axes[idx].set_ylabel('Y', fontsize=10)
        axes[idx].set_title(f'{model_name} Test Results', fontsize=12)
        axes[idx].legend(fontsize=8)
        axes[idx].grid(True, alpha=0.3)

        # Thêm text box với metrics
        textstr = f'MSE: {results["mse"]:.6f}\nRMSE: {results["rmse"]:.4f}\nMean Dist: {results["mean_distance"]:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        axes[idx].text(0.02, 0.98, textstr, transform=axes[idx].transAxes, fontsize=8,
                       verticalalignment='top', bbox=props)

        # Đảm bảo tỷ lệ trục bằng nhau
        axes[idx].axis('equal')

    plt.tight_layout()
    output_path = os.path.join(data_folder, 'combined_test_results.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()  # Hiển thị biểu đồ lên màn hình
    print(f"Combined test results visualization saved as '{output_path}'")


def display_comparison_table(ann_results, ml_results, data_folder):
    """
    Hiển thị và lưu bảng so sánh kết quả của các mô hình (MSE, RMSE, Mean Distance, ANN Improvement)
    Hiển thị bảng phụ so sánh % cải thiện của các mô hình ML so với ANN trên terminal

    Args:
        ann_results: Dictionary chứa kết quả đánh giá của ANN
        ml_results: Dictionary chứa kết quả đánh giá của các thuật toán ML
        data_folder: Thư mục để lưu bảng CSV
    """
    model_names = ['ANN', 'Random Forest', 'KNN', 'Linear Regression']
    all_ml_model_names = ['Random Forest', 'Gradient Boosting', 'Extra Trees',
                          'Linear Regression', 'K-Nearest Neighbors', 'Decision Tree']
    if 'XGBoost' in ml_results:
        all_ml_model_names.append('XGBoost')

    # Bảng chính (cho các mô hình trong biểu đồ 1x4)
    data = {
        'Model': [],
        'MSE': [],
        'RMSE': [],
        'Mean Distance': [],
        'ANN Improvement (%)': []
    }

    # Bảng phụ (cho tất cả mô hình ML so sánh với ANN)
    ml_comparison_data = {
        'Model': [],
        'RMSE': [],
        'Improvement vs ANN (%)': []
    }

    ann_rmse = ann_results['rmse']

    # Thêm kết quả ANN cho bảng chính
    data['Model'].append('ANN')
    data['MSE'].append(ann_results['mse'])
    data['RMSE'].append(ann_results['rmse'])
    data['Mean Distance'].append(ann_results['mean_distance'])
    data['ANN Improvement (%)'].append(0.0)  # ANN so với chính nó

    # Thêm kết quả ML models cho cả hai bảng
    for model_name in model_names[1:]:
        if model_name in ml_results:
            # Bảng chính
            data['Model'].append(model_name)
            data['MSE'].append(ml_results[model_name]['mse'])
            data['RMSE'].append(ml_results[model_name]['rmse'])
            data['Mean Distance'].append(ml_results[model_name]['mean_distance'])
            improvement = ((ml_results[model_name]['rmse'] - ann_rmse) / ml_results[model_name]['rmse']) * 100
            data['ANN Improvement (%)'].append(improvement)
        else:
            print(f"No results for {model_name}, skipping in comparison table.")

    # Thêm kết quả ML models cho bảng phụ
    for model_name in all_ml_model_names:
        if model_name in ml_results:
            ml_comparison_data['Model'].append(model_name)
            ml_comparison_data['RMSE'].append(ml_results[model_name]['rmse'])
            improvement = ((ml_results[model_name]['rmse'] - ann_rmse) / ml_results[model_name]['rmse']) * 100
            ml_comparison_data['Improvement vs ANN (%)'].append(improvement)
        else:
            print(f"No results for {model_name}, skipping in ML comparison table.")

    # Tạo DataFrame cho bảng chính
    df = pd.DataFrame(data)

    # Định dạng số thập phân cho bảng chính
    df['MSE'] = df['MSE'].round(6)
    df['RMSE'] = df['RMSE'].round(4)
    df['Mean Distance'] = df['Mean Distance'].round(4)
    df['ANN Improvement (%)'] = df['ANN Improvement (%)'].round(1)

    # Hiển thị bảng chính
    print("\nComparison Table for All Models:")
    print(df.to_string(index=False))

    # Lưu bảng chính vào CSV
    output_path = os.path.join(data_folder, 'comparison_table.csv')
    df.to_csv(output_path, index=False)
    print(f"Comparison table saved as '{output_path}'")

    # Tạo DataFrame cho bảng phụ
    ml_df = pd.DataFrame(ml_comparison_data)

    # Định dạng số thập phân cho bảng phụ
    ml_df['RMSE'] = ml_df['RMSE'].round(4)
    ml_df['Improvement vs ANN (%)'] = ml_df['Improvement vs ANN (%)'].round(1)

    # Hiển thị bảng phụ trên terminal
    print("\nML Models Improvement Compared to ANN (based on RMSE):")
    print(ml_df.to_string(index=False))


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    data_folder = "data"
    test_size = 0.2  # Định nghĩa test_size
    sensors_to_turn_off = 0  # Tắt 1 cảm biến (có thể thay đổi: 0, 1, 2, 3, 4)

    try:
        # Load dữ liệu
        print("Loading data...")
        intensities, coordinates, scaler_x, scaler_y = load_all_data(data_folder, sensors_to_turn_off=sensors_to_turn_off)

        print(f"Shape of intensities: {intensities.shape}")
        print(f"Shape of coordinates: {coordinates.shape}")

        # Chia dữ liệu train/test (80/20)
        print("Splitting data into train/test sets...")
        train_intensities, train_coordinates, test_intensities, test_coordinates = split_train_test(
            intensities, coordinates, test_size=test_size, seed=42
        )

        # Lưu lại indices của test set để biết vị trí trong file gốc
        np.random.seed(42)  # Sử dụng cùng seed như trong split_train_test
        n_samples = len(intensities)
        n_test = int(n_samples * test_size)
        n_train = n_samples - n_test
        indices = np.random.permutation(n_samples)
        test_indices = indices[n_train:]

        # Denormalize coordinates cho ML models (chúng hoạt động tốt hơn với dữ liệu gốc)
        train_coordinates_original = scaler_y.inverse_transform(train_coordinates)
        test_coordinates_original = scaler_y.inverse_transform(test_coordinates)
        train_intensities_original = scaler_x.inverse_transform(train_intensities)
        test_intensities_original = scaler_x.inverse_transform(test_intensities)

        print("\n" + "=" * 80)
        print("TRAINING AND COMPARING MULTIPLE ALGORITHMS")
        print("=" * 80)

        # 1. Train và đánh giá các thuật toán ML truyền thống
        print("\n1. TRADITIONAL MACHINE LEARNING ALGORITHMS")
        print("-" * 50)

        ml_comparison = MLModelComparison()
        ml_comparison.train_all_models(train_intensities_original, train_coordinates_original)
        ml_results = ml_comparison.evaluate_all_models(test_intensities_original, test_coordinates_original)

        # In bảng so sánh ML models
        ml_comparison.print_comparison_table()

        # Feature importance cho Random Forest
        feature_names = ['P_rec_A1', 'P_rec_A2', 'P_rec_A3', 'P_rec_A4']
        ml_comparison.print_feature_importance('Random Forest', feature_names)
        ml_comparison.print_feature_importance('Gradient Boosting', feature_names)

        # 2. Train và đánh giá ANN với MAML
        print("\n2. ARTIFICIAL NEURAL NETWORK (ANN) WITH MAML")
        print("-" * 50)

        # Tạo tasks từ dữ liệu train
        print("Preparing MAML tasks...")
        tasks = prepare_maml_tasks(train_intensities, train_coordinates, n_tasks=4, n_shot=5, n_query=15)
        print(f"Created {len(tasks)} tasks for MAML training")

        # Khởi tạo ANN model
        print("Initializing ANN model...")
        model = ANN(input_size=4, hidden_sizes=[128, 64, 32], output_size=2, dropout_rate=0.2)
        model.print_architecture()

        # Train model
        print("Starting MAML training...")
        train_maml(model, tasks, inner_lr=0.01, outer_lr=0.001, n_iterations=2000)
        print("Training completed!")

        # Đánh giá trên tập test
        print("\nEvaluating ANN on test set...")
        ann_results = evaluate_model(model, test_intensities, test_coordinates, scaler_y)

        print(f"\nANN Test Results:")
        print(f"  MSE:  {ann_results['mse']:.6f}")
        print(f"  RMSE: {ann_results['rmse']:.4f}")
        print(f"  Mean Distance Error: {ann_results['mean_distance']:.4f}")

        # 3. So sánh tất cả các thuật toán
        print("\n3. COMPREHENSIVE COMPARISON")
        print("-" * 50)

        compare_with_ann(ann_results, ml_results)
        display_comparison_table(ann_results, ml_results, data_folder)

        # 4. Hiển thị thống kê chi tiết cho ANN
        print("\n4. DETAILED ANN STATISTICS")
        print("-" * 50)
        print_detailed_statistics(ann_results)

        # 5. Hiển thị một số ví dụ dự đoán
        print(f"\n5. SAMPLE PREDICTIONS (ANN)")
        print("-" * 50)
        test_intensities_original_for_display = scaler_x.inverse_transform(test_intensities)

        for i in range(min(5, len(ann_results['predictions']))):
            pred = ann_results['predictions'][i]
            actual = ann_results['actual'][i]
            dist = ann_results['distances'][i]
            intensity = test_intensities_original_for_display[i]
            global_index = test_indices[i]

            # Lấy vị trí trong ma trận P_rec_A1
            row, col = get_position_in_matrix(global_index)

            print(f"  Sample {i + 1}:")
            print(f"    P_rec_A1 position: Row {row + 1}, Col {col + 1} (1-indexed)")
            print(f"    Intensity: [{intensity[0]:.6f}, {intensity[1]:.6f}, {intensity[2]:.6f}, {intensity[3]:.6f}]")
            print(f"    Predicted: ({pred[0]:.2f}, {pred[1]:.2f})")
            print(f"    Actual: ({actual[0]:.2f}, {actual[1]:.2f})")
            print(f"    Distance: {dist:.4f}")
            print()

        # 6. Vẽ biểu đồ kết quả
        print("\n6. GENERATING VISUALIZATIONS")
        print("-" * 50)
        plot_combined_test_results(ann_results, ml_results, test_coordinates_original, data_folder)

        # Ví dụ dự đoán với dữ liệu mới
        print(f"\nExample prediction with new data (ANN):")
        example_intensity = np.array([[0.147700798462724, 0.0392294905750506, 0.36244501410545, 0.0573333596463236]])
        example_intensity_scaled = scaler_x.transform(example_intensity)
        example_intensity_scaled = torch.tensor(example_intensity_scaled, dtype=torch.float32)

        prediction_scaled = predict(model, example_intensity_scaled)
        prediction = scaler_y.inverse_transform(prediction_scaled.numpy())

        print(
            f"Input intensity: [{example_intensity[0][0]:.6f}, {example_intensity[0][1]:.6f}, {example_intensity[0][2]:.6f}, {example_intensity[0][3]:.6f}]")
        print(f"Predicted coordinates: X={prediction[0, 0]:.2f}, Y={prediction[0, 1]:.2f}")

        # So sánh với best ML model
        best_ml_name, best_ml_model, best_ml_results = ml_comparison.get_best_model('rmse')
        if best_ml_model is not None:
            ml_prediction = best_ml_model.predict(example_intensity)
            print(f"\nComparison with best ML model ({best_ml_name}):")
            print(f"ML Predicted coordinates: X={ml_prediction[0, 0]:.2f}, Y={ml_prediction[0, 1]:.2f}")

        print("\n" + "=" * 80)
        print("TRAINING AND EVALUATION COMPLETED SUCCESSFULLY!")
        print("=" * 80)

        # Final summary
        print(f"\nFINAL SUMMARY:")
        print(f"- Tested {len(ml_results) + 1} algorithms")
        print(f"- Best ML algorithm: {best_ml_name} (RMSE: {best_ml_results['rmse']:.4f})")
        print(f"- ANN performance: RMSE: {ann_results['rmse']:.4f}")

        if ann_results['rmse'] < best_ml_results['rmse']:
            print("🎉 ANN outperforms all traditional ML algorithms!")
        else:
            improvement = ((ann_results['rmse'] - best_ml_results['rmse']) / best_ml_results['rmse']) * 100
            print(f"📊 Best ML algorithm outperforms ANN by {improvement:.1f}%")

    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()