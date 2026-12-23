import torch
import torch.nn as nn

class MLPHead(nn.Module):
    """
    MLP-based prediction head for antibody neutralization.

    This head:
    - Receives token-level embeddings from the AntiBERTy backbone.
    - Applies masked mean pooling over the sequence dimension.
    - Uses a configurable multi-layer perceptron (MLP) for
      binary classification (neutralizing vs non-neutralizing).
    """
    def __init__(self, input_dim, num_hidden_layers, hidden_layer_dims, activation_fn, dropout_rate):
        super(MLPHead, self).__init__()

        # Build a configurable MLP dynamically
        mlp_layers = []
        current_dim = input_dim

        # Select the correct dropout layer based on activation function (AlphaDropout for SELU, standard Dropout otherwise)
        dropout_layer = nn.AlphaDropout if activation_fn is nn.SELU else nn.Dropout

        # Build the hidden layers
        for i in range(num_hidden_layers):
            mlp_layers.append(nn.Linear(current_dim, hidden_layer_dims[i]))
            mlp_layers.append(activation_fn())
            mlp_layers.append(dropout_layer(p=dropout_rate))
            current_dim = hidden_layer_dims[i]

        # Final output layer (binary classification logit)
        mlp_layers.append(nn.Linear(current_dim, 1))

        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x, attention_mask=None):
        """
        Forward pass for the MLP head.

        Inputs:
        - x: tensor of shape (B, L, H), token-level embeddings.
        - attention_mask: optional tensor (B, L) to ignore padding tokens.

        Output:
        - logits of shape (B, 1)
        """
         # Masked mean pooling over the sequence dimension
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()  # (B,L,1)
            x = x * mask
            pooled_output = x.sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        else:
            pooled_output = torch.mean(x, dim=1)

        # MLP classification head
        output = self.mlp(pooled_output)
        return output


class CNN1DNeutralizationHead(nn.Module):
    """
    1D CNN head for neutralization prediction.
    - Treats the sequence length as the temporal dimension.
    - Applies 1D convolutions over token embeddings.
    - Uses pooling and dropout for regularization.
    - Outputs a single logit for binary classification.
    """
    def __init__(self, input_dim, num_filters=64, kernel_size=3, pooling_strategy="max",
                 add_second_pooling=False, dropout_rate=0.5):
        super(CNN1DNeutralizationHead, self).__init__()

        # Convolutional feature extractor
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=num_filters,
                               kernel_size=kernel_size, padding=1)
        self.relu = nn.ReLU()

        # Pooling strategy selection
        if pooling_strategy == "max":
            self.pool1 = nn.MaxPool1d(kernel_size=2)
        elif pooling_strategy == "average":
            self.pool1 = nn.AvgPool1d(kernel_size=2)
        else:
            raise ValueError("Pooling strategy must be 'max' or 'average'.")
        
        # Optional second pooling layer
        self.add_second_pooling = add_second_pooling
        if self.add_second_pooling:
            if pooling_strategy == "max":
                self.pool2 = nn.MaxPool1d(kernel_size=2)
            elif pooling_strategy == "average":
                self.pool2 = nn.AvgPool1d(kernel_size=2)
        
        # Regularization + final classifier
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x, attention_mask=None):
        """
        Forward pass for the CNN head.

        Inputs:
        - x: tensor of shape (B, L, H), token-level embeddings.
        - attention_mask: optional tensor (B, L) for padding-aware masking.

        Output:
        - logits of shape (B, 1)
        """
        # Input validation and reshaping
        if x.dim() != 3:
            raise ValueError(f"Expected 3D tensor, got {x.shape}")
    
        # Convert to (B, H, L) for Conv1D
        x = x.permute(0, 2, 1)  # → (batch, hidden_dim, seq_len)

        # Optional masking of padded positions
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).float()   # (B,1,L)
            x = x * mask

        if x.shape[1] != self.conv1.in_channels:
            raise ValueError(f"Conv1d expected {self.conv1.in_channels} channels, got {x.shape[1]}")
        
        # Convolution + pooling blocks
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool1(x)
        if self.add_second_pooling:
            x = self.pool2(x)

        # Global pooling + classification
        x = self.dropout(x)
        x = torch.mean(x, dim=2) # global average pooling
        x = self.fc(x)
        return x
