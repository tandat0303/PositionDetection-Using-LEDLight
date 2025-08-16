import numpy as np
import pandas as pd
import os
import torch
from sklearn.preprocessing import StandardScaler


def reduce_matrix_size(matrix, target_size=10):
    """
    Giảm kích thước ma trận từ 25x25 xuống target_size x target_size (mặc định 10x10)
    bằng cách giữ lại các hàng và cột được chọn đều nhau.

    Args:
        matrix: Ma trận đầu vào (numpy array, shape: 25x25)
        target_size: Kích thước mục tiêu (mặc định 10)

    Returns:
        Ma trận đã giảm kích thước (shape: target_size x target_size)
    """
    original_size = matrix.shape[0]
    if original_size != 25:
        raise ValueError(f"Expected matrix size 25x25, got {matrix.shape}")

    # Tính bước nhảy để chọn đều các hàng/cột
    step = original_size // target_size  # Bước nhảy ~2.5, sẽ chọn đều
    indices = np.linspace(0, original_size - 1, target_size, dtype=int)

    # Lấy các hàng và cột được chọn
    reduced_matrix = matrix[indices][:, indices]
    return reduced_matrix


def load_all_data(data_folder, sensors_to_turn_off=0):
    """
    Load dữ liệu từ các file CSV, giảm kích thước ma trận xuống 10x10, tắt số lượng cảm biến (bóng LED) được chỉ định

    Args:
        data_folder: Thư mục chứa các file CSV (P_rec_A*.csv, XR.csv, YR.csv)
        sensors_to_turn_off: Số lượng cảm biến muốn tắt (0: không tắt, 1: tắt 1 cảm biến, 2: tắt 2 cảm biến, ...)

    Returns:
        intensities: Dữ liệu cường độ ánh sáng (4 cột, numpy.ndarray)
        coordinates: Dữ liệu tọa độ (2 cột: X, Y, numpy.ndarray)
        scaler_x: Scaler cho intensities
        scaler_y: Scaler cho coordinates
    """
    print("Loading data from", data_folder)

    # Tìm tất cả các file P_rec_A*.csv
    p_rec_files = sorted([f for f in os.listdir(data_folder) if f.startswith('P_rec_A') and f.endswith('.csv')])
    if len(p_rec_files) != 4:
        raise ValueError(f"Expected 4 P_rec_A*.csv files, found {len(p_rec_files)}")

    # Đọc dữ liệu cường độ ánh sáng và giảm kích thước
    intensities = []
    for file in p_rec_files:
        p_rec = pd.read_csv(os.path.join(data_folder, file), header=None).values
        if p_rec.shape != (25, 25):  # Kiểm tra shape 25x25
            raise ValueError(f"Unexpected shape in {file}: {p_rec.shape}")
        p_rec_reduced = reduce_matrix_size(p_rec)
        intensities.append(p_rec_reduced.flatten())
    intensities = np.array(intensities).T  # Shape: (n_samples, 4)

    # Tắt cảm biến nếu được yêu cầu
    sensor_names = ['P_rec_A1', 'P_rec_A2', 'P_rec_A3', 'P_rec_A4']
    if sensors_to_turn_off > 0:
        if sensors_to_turn_off > len(sensor_names):
            raise ValueError(f"Cannot turn off {sensors_to_turn_off} sensors; only {len(sensor_names)} available")
        sensors_to_turn_off_indices = np.random.choice(len(sensor_names), size=sensors_to_turn_off, replace=False)
        turned_off_names = [sensor_names[i] for i in sensors_to_turn_off_indices]
        print(f"Turning off sensors: {turned_off_names} (indices: {sensors_to_turn_off_indices})")
        for idx in sensors_to_turn_off_indices:
            intensities[:, idx] = 0
    else:
        print("No sensors turned off")

    # Đọc tọa độ
    xr_files = [f for f in os.listdir(data_folder) if f == 'XR.csv']
    yr_files = [f for f in os.listdir(data_folder) if f == 'YR.csv']
    if not xr_files or not yr_files:
        raise FileNotFoundError("XR.csv or YR.csv not found")

    xr = pd.read_csv(os.path.join(data_folder, xr_files[0]), header=None).values
    yr = pd.read_csv(os.path.join(data_folder, yr_files[0]), header=None).values
    if xr.shape != (25, 25) or yr.shape != (25, 25):
        raise ValueError(f"Unexpected shape in XR.csv or YR.csv: {xr.shape}, {yr.shape}")

    # Giảm kích thước cho XR và YR
    xr_reduced = reduce_matrix_size(xr)
    yr_reduced = reduce_matrix_size(yr)

    print(f"Shape of intensities: {intensities.shape}")
    print(f"Shape of coordinates: {np.stack([xr_reduced.flatten(), yr_reduced.flatten()], axis=-1).shape}")

    intensities = np.array(intensities)  # Shape: (100, 4)
    coordinates = np.stack([xr_reduced.flatten(), yr_reduced.flatten()], axis=-1)  # Shape: (100, 2)

    # Kiểm tra NaN
    if np.any(np.isnan(intensities)) or np.any(np.isnan(coordinates)):
        raise ValueError("NaN values found in input data")

    # Chuẩn hóa dữ liệu
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    intensities = scaler_x.fit_transform(intensities)
    coordinates = scaler_y.fit_transform(coordinates)

    return intensities, coordinates, scaler_x, scaler_y


def split_train_test(intensities, coordinates, test_size=0.2, seed=42):
    """
    Chia dữ liệu thành train/test sets

    Args:
        intensities: Dữ liệu cường độ ánh sáng (numpy.ndarray)
        coordinates: Dữ liệu tọa độ (numpy.ndarray)
        test_size: Tỷ lệ test set
        seed: Random seed

    Returns:
        train_intensities, train_coordinates, test_intensities, test_coordinates (tất cả là numpy.ndarray)
    """
    np.random.seed(seed)
    n_samples = len(intensities)
    indices = np.random.permutation(n_samples)
    n_test = int(n_samples * test_size)
    n_train = n_samples - n_test

    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    train_intensities = intensities[train_indices]
    train_coordinates = coordinates[train_indices]
    test_intensities = intensities[test_indices]
    test_coordinates = coordinates[test_indices]

    print(f"Train samples: {len(train_intensities)}")
    print(f"Test samples: {len(test_intensities)}")

    return train_intensities, train_coordinates, test_intensities, test_coordinates


def prepare_maml_tasks(intensities, coordinates, n_tasks=4, n_shot=5, n_query=15, seed=42):
    """
    Chuẩn bị tasks cho MAML training

    Args:
        intensities: Dữ liệu cường độ ánh sáng (numpy.ndarray)
        coordinates: Dữ liệu tọa độ (numpy.ndarray)
        n_tasks: Số lượng tasks
        n_shot: Số lượng support samples mỗi task
        n_query: Số lượng query samples mỗi task
        seed: Random seed

    Returns:
        List của tasks (mỗi task là tuple: support_x, support_y, query_x, query_y, tất cả là torch.Tensor)
    """
    np.random.seed(seed)
    n_samples = len(intensities)
    tasks = []
    total_samples = n_samples // n_tasks

    if total_samples < n_shot + n_query:
        raise ValueError(f"Not enough samples per task ({total_samples} < {n_shot + n_query})")

    for i in range(n_tasks):
        start_idx = i * total_samples
        end_idx = (i + 1) * total_samples

        task_data = intensities[start_idx:end_idx]
        task_labels = coordinates[start_idx:end_idx]

        if len(task_data) == 0:
            raise ValueError(f"Task {i} has no data")

        # Shuffle indices
        indices = np.random.permutation(len(task_data))
        support_indices = indices[:n_shot]
        query_indices = indices[n_shot:n_shot + n_query]

        # Chuyển thành torch.Tensor
        support_x = torch.tensor(task_data[support_indices], dtype=torch.float32)
        support_y = torch.tensor(task_labels[support_indices], dtype=torch.float32)
        query_x = torch.tensor(task_data[query_indices], dtype=torch.float32)
        query_y = torch.tensor(task_labels[query_indices], dtype=torch.float32)

        tasks.append((support_x, support_y, query_x, query_y))

    return tasks