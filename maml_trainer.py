import torch
import torch.nn as nn
from torch import optim
import math
import torch.nn.functional as F


def forward_with_weights(model, x, weights):
    """
    Forward pass với custom weights cho ANN model
    """
    # Kiểm tra loại model
    if hasattr(model, 'layers') and isinstance(model.layers, nn.ModuleList):  # ANN model mới
        current_input = x

        # Duyệt qua các layers
        for i, layer in enumerate(model.layers[:-1]):  # All layers except the last
            weight_name = f'layers.{i}.weight'
            bias_name = f'layers.{i}.bias'

            if weight_name in weights and bias_name in weights:
                current_input = F.linear(current_input, weights[weight_name], weights[bias_name])
                current_input = F.relu(current_input)
                current_input = F.dropout(current_input, p=model.dropout_rate, training=model.training)

        # Output layer (no activation)
        final_layer_idx = len(model.layers) - 1
        weight_name = f'layers.{final_layer_idx}.weight'
        bias_name = f'layers.{final_layer_idx}.bias'

        if weight_name in weights and bias_name in weights:
            current_input = F.linear(current_input, weights[weight_name], weights[bias_name])

        return current_input

    else:  # SimpleANN model
        # Giữ nguyên logic cũ cho SimpleANN
        x = F.linear(x, weights['layer1.weight'], weights['layer1.bias'])
        x = F.relu(x)
        x = F.dropout(x, p=0.1, training=model.training)
        x = F.linear(x, weights['layer2.weight'], weights['layer2.bias'])
        x = F.relu(x)
        x = F.dropout(x, p=0.1, training=model.training)
        x = F.linear(x, weights['layer3.weight'], weights['layer3.bias'])
        return x


def train_maml(model, tasks, inner_lr=0.01, outer_lr=0.001, n_iterations=2000, inner_steps=1):
    """
    Train model using MAML algorithm

    Args:
        model: Neural network model
        tasks: List of tasks, each containing (support_x, support_y, query_x, query_y)
        inner_lr: Learning rate for inner loop
        outer_lr: Learning rate for outer loop (meta-learning)
        n_iterations: Number of meta-training iterations
        inner_steps: Number of gradient steps in inner loop
    """
    meta_optimizer = optim.Adam(model.parameters(), lr=outer_lr)
    criterion = nn.MSELoss()

    print(f"Starting MAML training with {len(tasks)} tasks...")
    print(f"Inner LR: {inner_lr}, Outer LR: {outer_lr}, Iterations: {n_iterations}")

    for iteration in range(n_iterations):
        meta_optimizer.zero_grad()
        total_meta_loss = 0.0

        for task_idx, (support_x, support_y, query_x, query_y) in enumerate(tasks):
            # Clone current model parameters for fast adaptation
            fast_weights = {name: param.clone() for name, param in model.named_parameters()}

            # Inner loop: adapt to current task
            for step in range(inner_steps):
                # Forward pass with current fast weights
                support_pred = forward_with_weights(model, support_x, fast_weights)
                inner_loss = criterion(support_pred, support_y)

                # Compute gradients with respect to fast weights
                grads = torch.autograd.grad(inner_loss, fast_weights.values(), create_graph=True)

                # Update fast weights
                for (name, param), grad in zip(fast_weights.items(), grads):
                    fast_weights[name] = param - inner_lr * grad

            # Meta-update: compute loss on query set with adapted weights
            query_pred = forward_with_weights(model, query_x, fast_weights)
            meta_loss = criterion(query_pred, query_y)
            total_meta_loss += meta_loss

        # Average meta loss across all tasks
        if tasks:
            avg_meta_loss = total_meta_loss / len(tasks)
            avg_meta_loss.backward()
            meta_optimizer.step()

            # Print progress
            if iteration % 100 == 0:
                rmse = math.sqrt(avg_meta_loss.item())
                print(f"Iteration {iteration:4d}, MSE: {avg_meta_loss.item():.6f}, RMSE: {rmse:.6f}")

    print("MAML training completed!")


def predict(model, intensity):
    """
    Make prediction using trained model

    Args:
        model: Trained neural network model
        intensity: Input intensity data (numpy array or tensor)

    Returns:
        Predicted coordinates
    """
    model.eval()
    with torch.no_grad():
        if not isinstance(intensity, torch.Tensor):
            intensity = torch.FloatTensor(intensity)
        prediction = model(intensity)
    model.train()
    return prediction


def evaluate_model(model, test_intensities, test_coordinates, scaler_y):
    """
    Đánh giá hiệu suất model trên tập test

    Args:
        model: Model đã được train
        test_intensities: Dữ liệu test (đã được chuẩn hóa)
        test_coordinates: Tọa độ thực tế test (đã được chuẩn hóa)
        scaler_y: Scaler để denormalize tọa độ

    Returns:
        Dictionary chứa các metrics đánh giá
    """
    model.eval()
    with torch.no_grad():
        test_intensities_tensor = torch.FloatTensor(test_intensities)
        predictions_scaled = model(test_intensities_tensor)

        # Denormalize predictions và actual coordinates
        predictions = scaler_y.inverse_transform(predictions_scaled.numpy())
        actual = scaler_y.inverse_transform(test_coordinates)

        # Tính toán MSE tổng thể
        mse = float(torch.mean((torch.FloatTensor(predictions) - torch.FloatTensor(actual)) ** 2))
        rmse = math.sqrt(mse)

        # Tính khoảng cách Euclidean cho mỗi điểm
        distances = torch.sqrt(torch.sum((torch.FloatTensor(predictions) - torch.FloatTensor(actual)) ** 2, dim=1))
        mean_distance = float(torch.mean(distances))

    model.train()

    return {
        'mse': mse,
        'rmse': rmse,
        'mean_distance': mean_distance,
        'predictions': predictions,
        'actual': actual,
        'distances': distances.numpy()
    }
