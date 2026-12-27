# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from torch import Tensor, nn


class FCEmbedding(nn.Module):
    """Fully-connected multi-layer neural network to be used as embedding network.

    Examples
    --------

    ::

        import torch
        from sbi.neural_nets.embedding_nets import FCEmbedding

        embedding_net = FCEmbedding(
            input_dim=8,
            output_dim=20,
        )

        x = torch.randn(32, 8)
        embeddings = embedding_net(x)

        print(embeddings.shape)
        # torch.Size([32, 20])
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 20,
        num_layers: int = 2,
        num_hiddens: int = 50,
        enable_layer_norm: bool = False,
        activation: type[nn.Module] = nn.ReLU,
    ):
        """Fully-connected multi-layer neural network to be used as embedding network.

        Args:
            input_dim: Dimensionality of input that will be passed to the embedding net.
            output_dim: Dimensionality of the output.
            num_layers: Number of linear layers, at least 2: the first and the last
                layer are always built.
            num_hiddens: Number of hidden units in each layer of the embedding network.
            enable_layer_norm: Enable layer normalization. Default is False.
            activation: Activation function of the hidden layers. Default is nn.ReLU.
                The output layer is linear.
        """
        super().__init__()
        if num_layers < 2:
            raise ValueError(
                f"A fully-connected embedding net needs at least 2 layers, got "
                f"{num_layers}. Earlier sbi versions built 2 layers in this case, so "
                "pass 2 to get the same net."
            )
        layer_norm = nn.LayerNorm if enable_layer_norm else nn.Identity
        layers = [
            nn.Linear(input_dim, num_hiddens),
            layer_norm(num_hiddens),
            activation(),
        ]
        # first and last layer is defined by the input and output dimension.
        # therefore the "number of hidden layers" is num_layers-2
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(num_hiddens, num_hiddens))
            layers.append(layer_norm(num_hiddens))
            layers.append(activation())
        layers.append(nn.Linear(num_hiddens, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Network forward pass.

        Args:
            x: Input tensor (batch_size, num_features)

        Returns:
            Network output (batch_size, num_features).
        """
        return self.net(x)
