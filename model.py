import torch
import torch.nn as nn
import torch.nn.functional as F


class ANN(nn.Module):
    """
    Artificial Neural Network (ANN) model for position prediction
    Optimized for MAML compatibility

    Architecture:
    - Input layer: 4 features (P_rec data)
    - Hidden layers: Multiple fully connected layers
    - Output layer: 2 coordinates (X, Y)
    - Activation: ReLU for hidden layers
    - Regularization: Dropout only (no BatchNorm for MAML compatibility)
    """

    def __init__(self, input_size=4, hidden_sizes=[128, 64, 32], output_size=2, dropout_rate=0.2):
        super(ANN, self).__init__()

        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.dropout_rate = dropout_rate

        # Tạo các linear layers
        self.layers = nn.ModuleList()
        prev_size = input_size

        # Hidden layers
        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size

        # Output layer
        self.layers.append(nn.Linear(prev_size, output_size))

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize weights using Xavier/Glorot initialization
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        """
        Forward pass through the network

        Args:
            x: Input tensor of shape (batch_size, input_size)

        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        for i, layer in enumerate(self.layers[:-1]):  # All layers except the last
            x = layer(x)
            x = torch.relu(x)
            x = self.dropout(x)

        # Output layer (no activation)
        x = self.layers[-1](x)
        return x

    def get_model_info(self):
        """
        Get information about the model architecture
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        info = {
            'model_type': 'Artificial Neural Network (ANN)',
            'input_size': self.input_size,
            'hidden_sizes': self.hidden_sizes,
            'output_size': self.output_size,
            'dropout_rate': self.dropout_rate,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'layers': len(self.hidden_sizes) + 1  # +1 for output layer
        }

        return info

    def print_architecture(self):
        """
        Print detailed architecture of the network
        """
        print("\n" + "=" * 60)
        print("ANN MODEL ARCHITECTURE")
        print("=" * 60)

        info = self.get_model_info()
        print(f"Model Type: {info['model_type']}")
        print(f"Input Size: {info['input_size']}")
        print(f"Hidden Layers: {info['hidden_sizes']}")
        print(f"Output Size: {info['output_size']}")
        print(f"Dropout Rate: {info['dropout_rate']}")
        print(f"Total Layers: {info['layers']}")
        print(f"Total Parameters: {info['total_parameters']:,}")
        print(f"Trainable Parameters: {info['trainable_parameters']:,}")

        print(f"\nDetailed Architecture:")
        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1:
                print(f"  Hidden Layer {i + 1}: {layer} -> ReLU -> Dropout({self.dropout_rate})")
            else:
                print(f"  Output Layer: {layer}")

        print("=" * 60)


class SimpleANN(nn.Module):
    """
    Simplified ANN model (similar to original MLP but with ANN naming)
    """

    def __init__(self, input_size=4, output_size=2):
        super(SimpleANN, self).__init__()

        self.input_size = input_size
        self.output_size = output_size

        # Define layers
        self.layer1 = nn.Linear(input_size, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, output_size)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        """Forward pass"""
        x = F.relu(self.layer1(x))
        x = self.dropout(x)
        x = F.relu(self.layer2(x))
        x = self.dropout(x)
        x = self.layer3(x)
        return x

    def get_model_info(self):
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        return {
            'model_type': 'Simple ANN',
            'input_size': self.input_size,
            'output_size': self.output_size,
            'total_parameters': total_params
        }


# Alias for backward compatibility
MLP = SimpleANN  # Keep MLP as alias to SimpleANN
