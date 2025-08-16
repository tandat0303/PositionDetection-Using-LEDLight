import matplotlib.pyplot as plt
import numpy as np


def plot_test_results(test_results):
    """
    Vẽ biểu đồ 2D đơn giản với tọa độ X và Y

    Args:
        test_results: Dictionary chứa kết quả đánh giá từ evaluate_model
    """
    predictions = test_results['predictions']
    actual = test_results['actual']

    # Tạo figure đơn giản
    plt.figure(figsize=(10, 8))

    # Vẽ các điểm thực tế và dự đoán
    plt.scatter(actual[:, 0], actual[:, 1], alpha=0.6, label='Actual positions',
                color='blue', s=50, edgecolors='black', linewidth=0.5)
    plt.scatter(predictions[:, 0], predictions[:, 1], alpha=0.6, label='Predicted positions',
                color='red', s=50, edgecolors='black', linewidth=0.5)

    # Vẽ lines kết nối actual và predicted positions (chỉ một số điểm để tránh rối)
    n_lines = min(20, len(actual))  # Chỉ vẽ 20 đường đầu tiên
    for i in range(n_lines):
        plt.plot([actual[i, 0], predictions[i, 0]],
                 [actual[i, 1], predictions[i, 1]],
                 'gray', alpha=0.3, linewidth=0.8)

    plt.xlabel('X Coordinate', fontsize=12)
    plt.ylabel('Y Coordinate', fontsize=12)
    plt.title('Position Comparison: Actual vs Predicted', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Thêm text box với metrics
    textstr = f'MSE: {test_results["mse"]:.6f}\nRMSE: {test_results["rmse"]:.4f}\nMean Distance: {test_results["mean_distance"]:.4f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props)

    # Đảm bảo tỷ lệ trục bằng nhau
    plt.axis('equal')

    plt.tight_layout()
    plt.savefig('test_evaluation_results.png', dpi=300, bbox_inches='tight')
    plt.show()


def print_detailed_statistics(test_results):
    """
    In thống kê chi tiết về kết quả test

    Args:
        test_results: Dictionary chứa kết quả đánh giá từ evaluate_model
    """
    distances = test_results['distances']

    print("\n" + "=" * 60)
    print("DETAILED TEST STATISTICS")
    print("=" * 60)

    print(f"\nOverall Performance:")
    print(f"  MSE:  {test_results['mse']:.6f}")
    print(f"  RMSE: {test_results['rmse']:.4f}")

    print(f"\nDistance Error Statistics:")
    print(f"  Mean:     {np.mean(distances):.4f}")
    print(f"  Median:   {np.median(distances):.4f}")
    print(f"  Std Dev:  {np.std(distances):.4f}")
    print(f"  Min:      {np.min(distances):.4f}")
    print(f"  Max:      {np.max(distances):.4f}")
    print(f"  25th %:   {np.percentile(distances, 25):.4f}")
    print(f"  75th %:   {np.percentile(distances, 75):.4f}")
    print(f"  95th %:   {np.percentile(distances, 95):.4f}")

    # Tính tỷ lệ predictions trong các ngưỡng khoảng cách
    thresholds = [0.5, 1.0, 2.0, 5.0]
    print(f"\nAccuracy within distance thresholds:")
    for threshold in thresholds:
        accuracy = np.mean(distances <= threshold) * 100
        print(f"  Within {threshold:3.1f} units: {accuracy:5.1f}%")
