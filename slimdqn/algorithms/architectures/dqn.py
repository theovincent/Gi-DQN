from typing import Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp


class Stack(nn.Module):
    """Stack of pooling and convolutional blocks with residual connections."""

    stack_size: int

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.xavier_uniform()
        x = nn.Conv(features=self.stack_size, kernel_size=(3, 3), kernel_init=initializer)(x)
        x = nn.max_pool(x, window_shape=(3, 3), padding="SAME", strides=(2, 2))

        for _ in range(2):
            block_input = x
            x = nn.relu(x)
            x = nn.relu(nn.Conv(features=self.stack_size, kernel_size=(3, 3))(x))
            x = nn.Conv(features=self.stack_size, kernel_size=(3, 3))(x)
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


def rope_2d_angles(height: int, width: int, head_dim: int, base: float = 100.0):
    """Axial 2D RoPE angles for a (height x width) grid of patches.

    The head_dim / 2 rotation pairs are split between the row axis (first half) and the column axis (second half).
    Returns an array of shape (height * width, head_dim // 2).
    """
    assert head_dim % 2 == 0, "The head dimension must be even to use RoPE."
    n_pairs = head_dim // 2
    n_pairs_row = n_pairs - n_pairs // 2
    n_pairs_col = n_pairs // 2

    rows, cols = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing="ij")
    rows, cols = rows.reshape(-1).astype(jnp.float32), cols.reshape(-1).astype(jnp.float32)
    freqs_row = 1.0 / (base ** (jnp.arange(n_pairs_row, dtype=jnp.float32) / n_pairs_row))
    freqs_col = 1.0 / (base ** (jnp.arange(n_pairs_col, dtype=jnp.float32) / max(n_pairs_col, 1)))

    return jnp.concatenate([rows[:, None] * freqs_row[None], cols[:, None] * freqs_col[None]], axis=-1)


def apply_rope(x, angles):
    """x: (..., n_tokens, n_heads, head_dim), angles: (n_tokens, head_dim // 2)"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = jnp.cos(angles)[:, None, :], jnp.sin(angles)[:, None, :]

    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


class RoPEAttention(nn.Module):
    """Multi-head self-attention with 2D RoPE on the patch tokens. The CLS token (index 0) is not rotated."""

    n_heads: int
    grid_size: Tuple[int, int]

    @nn.compact
    def __call__(self, x):
        n_tokens, dim = x.shape[-2], x.shape[-1]
        assert dim % self.n_heads == 0, "The token dimension must be divisible by the number of heads."
        head_dim = dim // self.n_heads

        # separate (dim -> dim) projections as in ViT, so that xavier_uniform has the same scale as the original
        q, k, v = [
            nn.Dense(dim, kernel_init=nn.initializers.xavier_uniform(), name=name)(x).reshape(
                x.shape[:-1] + (self.n_heads, head_dim)
            )
            for name in ["query", "key", "value"]
        ]  # (batch, n_tokens, n_heads, head_dim)

        angles = rope_2d_angles(*self.grid_size, head_dim)
        assert angles.shape[0] == n_tokens - 1, "RoPE expects exactly one CLS token followed by the patch tokens."
        q = jnp.concatenate([q[..., :1, :, :], apply_rope(q[..., 1:, :, :], angles)], axis=-3)
        k = jnp.concatenate([k[..., :1, :, :], apply_rope(k[..., 1:, :, :], angles)], axis=-3)

        x = nn.dot_product_attention(q, k, v).reshape(x.shape[:-1] + (dim,))

        return nn.Dense(dim, kernel_init=nn.initializers.xavier_uniform(), name="proj")(x)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer encoder block."""

    n_heads: int
    mlp_ratio: int
    grid_size: Tuple[int, int]

    @nn.compact
    def __call__(self, x):
        dim = x.shape[-1]
        x = x + RoPEAttention(self.n_heads, self.grid_size)(nn.LayerNorm()(x))

        # MLP block as in ViT: xavier_uniform kernels and normal(1e-6) biases
        mlp_init = dict(kernel_init=nn.initializers.xavier_uniform(), bias_init=nn.initializers.normal(stddev=1e-6))
        y = nn.Dense(self.mlp_ratio * dim, **mlp_init)(nn.LayerNorm()(x))
        y = nn.Dense(dim, **mlp_init)(nn.gelu(y))

        return x + y


class ViTEncoder(nn.Module):
    """Patchify (conv with kernel = stride = patch_size over all channels), prepend a CLS token,
    apply transformer blocks with 2D RoPE on the patch tokens and return the normalized CLS token."""

    token_dim: int
    patch_size: int
    n_layers: int
    n_heads: int
    mlp_ratio: int

    @nn.compact
    def __call__(self, x):
        # (batch, 84, 84, 4) -> (batch, 12, 12, token_dim)
        x = nn.Conv(
            features=self.token_dim,
            kernel_size=(self.patch_size, self.patch_size),
            strides=(self.patch_size, self.patch_size),
            padding="VALID",
            kernel_init=nn.initializers.lecun_normal(),  # flax default, as in ViT
            name="tokenizer",
        )(x)
        batch_size, height, width, _ = x.shape
        x = x.reshape((batch_size, height * width, self.token_dim))

        # ViT initializes the CLS token to zeros but adds a learned normal(0.02) position embedding to it. Since the
        # CLS token receives no position information here, it is initialized like that sum. A zero CLS token would
        # enter the first LayerNorm with zero variance, where the gradient is scaled by 1 / sqrt(eps) = 1000.
        cls_token = self.param("cls_token", nn.initializers.normal(stddev=0.02), (1, 1, self.token_dim))
        x = jnp.concatenate([jnp.broadcast_to(cls_token, (batch_size, 1, self.token_dim)), x], axis=1)

        for _ in range(self.n_layers):
            x = TransformerBlock(self.n_heads, self.mlp_ratio, (height, width))(x)

        return nn.LayerNorm()(x[:, 0])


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

    @nn.compact
    def __call__(self, x):
        if self.architecture_type == "cnn":
            initializer = nn.initializers.xavier_uniform()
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
            initializer = nn.initializers.xavier_uniform()
            idx_feature_start = 3
            x = Stack(self.features[0])(jnp.array(x, ndmin=4) / 255.0)
            x = Stack(self.features[1])(x)
            x = nn.relu(Stack(self.features[2])(x))
            if self.gap:
                x = jnp.mean(x, axis=(1, 2))
            else:
                x = x.reshape((x.shape[0], -1))
        elif self.architecture_type == "transformer":
            initializer = nn.initializers.xavier_uniform()
            # transformer hyperparameters (only used when architecture_type == "transformer")
            # ViT-Small (embedding dim 384, 6 heads, MLP dim 1536) with 7x7 patches and 4 instead of 12 layers

            token_dim: int = 384
            patch_size: int = 7
            n_transformer_layers: int = 4
            n_attention_heads: int = 6
            mlp_ratio: int = 4

            # Only the last feature is used: the CLS token goes through a 2-layer MLP
            # (Dense(features[-1]) -> ReLU -> Dense(output)), either inside the heads or as a shared layer + linear heads.
            idx_feature_start = len(self.features) - 1
            x = ViTEncoder(token_dim, patch_size, n_transformer_layers, n_attention_heads, mlp_ratio)(
                jnp.array(x, ndmin=4) / 255.0
            )
        elif self.architecture_type == "fc":
            initializer = nn.initializers.lecun_normal()
            idx_feature_start = 0
        x = jnp.squeeze(x)

        for idx_layer in range(idx_feature_start, len(self.features) - 1 + int(self.linear_heads)):
            x = nn.Dense(self.features[idx_layer], kernel_init=initializer)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)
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
