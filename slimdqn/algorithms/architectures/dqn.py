from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp


class Stack(nn.Module):
    """Stack of pooling and convolutional blocks with residual connections."""

    stack_size: int
    # when None, the first convolution uses xavier_uniform and the block convolutions use the flax default (lecun_normal)
    initializer: nn.initializers.Initializer = None

    @nn.compact
    def __call__(self, x):
        initializer = self.initializer if self.initializer is not None else nn.initializers.xavier_uniform()
        block_initializer = self.initializer if self.initializer is not None else nn.linear.default_kernel_init
        x = nn.Conv(features=self.stack_size, kernel_size=(3, 3), kernel_init=initializer)(x)
        x = nn.max_pool(x, window_shape=(3, 3), padding="SAME", strides=(2, 2))

        for _ in range(2):
            block_input = x
            x = nn.relu(x)
            x = nn.relu(nn.Conv(features=self.stack_size, kernel_size=(3, 3), kernel_init=block_initializer)(x))
            x = nn.Conv(features=self.stack_size, kernel_size=(3, 3), kernel_init=block_initializer)(x)
            x += block_input

        return x


class Head(nn.Module):
    features: int
    n_actions: int
    initializer: nn.initializers.Initializer
    layer_norm: bool

    @nn.compact
    def __call__(self, x):
        if self.features is not None:
            x = nn.Dense(self.features, kernel_init=self.initializer)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)

        return nn.Dense(self.n_actions, kernel_init=self.initializer)(x)


def make_heads(n_heads):
    # the axis for the Bellman iterations in params should be 0 -> variable_axes={"params": 0}
    # the entire input should be vmapped -> in_axes=None
    # the Bellman iterations are before the action axis -> out_axes=0
    return nn.vmap(
        Head, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None, out_axes=0, axis_size=n_heads
    )


class DQNNet(nn.Module):
    features: Sequence[int]
    architecture_type: str
    layer_norm: bool
    gap: bool
    linear_heads: bool
    n_actions: int
    n_heads: int
    n_h_heads: int
    n_bins: int
    n_cos_embeddings: int = 64  # only used when quantile fractions (taus) are given (IQN)

    @nn.compact
    def __call__(self, x, taus=None):
        # IQN initializer from Dopamine, used for all the layers of the cnn and impala architectures
        iqn_initializer = nn.initializers.variance_scaling(1.0 / jnp.sqrt(3.0), "fan_in", "uniform")

        if self.architecture_type == "cnn":
            initializer = nn.initializers.xavier_uniform() if taus is None else iqn_initializer
            idx_feature_start = 3
            x = nn.Conv(features=self.features[0], kernel_size=(8, 8), strides=(4, 4), kernel_init=initializer)(
                jnp.array(x, ndmin=4) / 255.0
            )
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)

            x = nn.Conv(features=self.features[1], kernel_size=(4, 4), strides=(2, 2), kernel_init=initializer)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)
            x = nn.Conv(features=self.features[2], kernel_size=(3, 3), strides=(1, 1), kernel_init=initializer)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)
            if self.gap:
                x = jnp.mean(x, axis=(1, 2))
            else:
                x = x.reshape((x.shape[0], -1))
        elif self.architecture_type == "impala":
            initializer = nn.initializers.xavier_uniform() if taus is None else iqn_initializer
            stack_initializer = None if taus is None else iqn_initializer
            idx_feature_start = 3
            x = Stack(self.features[0], stack_initializer)(jnp.array(x, ndmin=4) / 255.0)
            x = Stack(self.features[1], stack_initializer)(x)
            x = nn.relu(Stack(self.features[2], stack_initializer)(x))
            if self.gap:
                x = jnp.mean(x, axis=(1, 2))
            else:
                x = x.reshape((x.shape[0], -1))
        elif self.architecture_type == "fc":
            initializer = nn.initializers.lecun_normal()
            idx_feature_start = 0
        x = jnp.squeeze(x)

        for idx_layer in range(idx_feature_start, len(self.features) - 1 + int(self.linear_heads)):
            x = nn.Dense(self.features[idx_layer], kernel_init=initializer)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)

        if taus is not None:
            # IQN: embed each quantile fraction tau with cos(pi * i * tau), i = 1, ..., n_cos_embeddings, followed by
            # a ReLU layer of the size of the state embedding. Both embeddings are merged with an element-wise product.
            # (..., dim) x (n_quantiles, dim) -> (..., n_quantiles, dim)
            cos_embeddings = jnp.cos(jnp.pi * jnp.arange(1, self.n_cos_embeddings + 1) * taus[:, None])
            tau_embeddings = nn.Dense(x.shape[-1], kernel_init=initializer, name="tau_embedding")(cos_embeddings)
            x = x[..., None, :] * nn.relu(tau_embeddings)

        if self.n_bins == 1:
            if self.n_heads == 1:
                q_vals = Head(
                    None if self.linear_heads else self.features[-1],
                    self.n_actions,
                    initializer,
                    self.layer_norm,
                    name="q_heads",
                )(x)
            else:
                if not self.linear_heads:
                    q_vals = make_heads(self.n_heads)(
                        self.features[-1], self.n_actions, initializer, self.layer_norm, name="q_heads"
                    )(x)
                else:
                    q_vals = Head(None, self.n_heads * self.n_actions, initializer, False, name="q_heads")(x).reshape(
                        (self.n_heads, self.n_actions)
                    )

            if self.n_h_heads == 0:
                return q_vals
            elif self.n_h_heads == 1:
                h_vals = Head(
                    None if self.linear_heads else self.features[-1],
                    self.n_actions,
                    initializer,
                    self.layer_norm,
                    name="h_heads",
                )(jax.lax.stop_gradient(x))
                return q_vals, h_vals
            else:
                if not self.linear_heads:
                    h_vals = make_heads(self.n_h_heads)(
                        None if self.linear_heads else self.features[-1],
                        self.n_actions,
                        initializer,
                        self.layer_norm,
                        name="h_heads",
                    )(jax.lax.stop_gradient(x))
                else:
                    h_vals = Head(None, self.n_h_heads * self.n_actions, initializer, False, name="h_heads")(
                        jax.lax.stop_gradient(x)
                    ).reshape((self.n_h_heads, self.n_actions))
                return q_vals, h_vals
        else:
            if self.n_heads == 1:
                q_vals = Head(
                    None if self.linear_heads else self.features[-1],
                    self.n_actions * self.n_bins,
                    initializer,
                    self.layer_norm,
                    name="q_heads",
                )(x).reshape((self.n_actions, self.n_bins))
            else:
                if not self.linear_heads:
                    q_vals = make_heads(self.n_heads)(
                        self.features[-1], self.n_actions * self.n_bins, initializer, self.layer_norm, name="q_heads"
                    )(x).reshape((self.n_heads, self.n_actions, self.n_bins))
                else:
                    q_vals = Head(
                        None, self.n_heads * self.n_actions * self.n_bins, initializer, False, name="q_heads"
                    )(x).reshape((self.n_heads, self.n_actions, self.n_bins))

            if self.n_h_heads == 0:
                return q_vals
            elif self.n_h_heads == 1:
                h_vals = Head(
                    None if self.linear_heads else self.features[-1],
                    self.n_actions * self.n_bins,
                    initializer,
                    self.layer_norm,
                    name="h_heads",
                )(jax.lax.stop_gradient(x)).reshape((self.n_actions, self.n_bins))
                return q_vals, h_vals
            else:
                if not self.linear_heads:
                    h_vals = make_heads(self.n_h_heads)(
                        None if self.linear_heads else self.features[-1],
                        self.n_actions * self.n_bins,
                        initializer,
                        self.layer_norm,
                        name="h_heads",
                    )(jax.lax.stop_gradient(x)).reshape((self.n_h_heads, self.n_actions, self.n_bins))
                else:
                    h_vals = Head(
                        None, self.n_h_heads * self.n_actions * self.n_bins, initializer, False, name="h_heads"
                    )(jax.lax.stop_gradient(x)).reshape((self.n_h_heads, self.n_actions, self.n_bins))
                return q_vals, h_vals
