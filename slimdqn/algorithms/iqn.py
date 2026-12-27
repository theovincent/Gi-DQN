from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax.core import FrozenDict

from slimdqn.algorithms.architectures.dqn import DQNNet
from slimdqn.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class IQN:
    def __init__(
        self,
        key: jax.random.PRNGKey,
        observation_dim,
        n_actions,
        features: list,
        architecture_type: str,
        layer_norm: bool,
        gap: bool,
        learning_rate: float,
        gamma: float,
        update_horizon: int,
        update_to_data: int,
        target_update_period: int,
        n_quantiles: int,
        n_quantiles_policy: int,
        kappa: float = 1.0,
        adam_eps: float = 1e-8,
    ):
        key_params, self.key = jax.random.split(key)
        self.network = DQNNet(
            features, architecture_type, layer_norm, gap, False, n_actions, n_heads=1, n_h_heads=0, n_bins=1
        )
        self.params = self.network.init(
            key_params, jnp.zeros(observation_dim, dtype=jnp.float32), jnp.zeros(n_quantiles, dtype=jnp.float32)
        )

        self.optimizer = optax.adam(learning_rate, eps=adam_eps)
        self.optimizer_state = self.optimizer.init(self.params)
        self.target_params = self.params

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.update_to_data = update_to_data
        self.target_update_period = target_update_period
        # N = N' = n_quantiles for the online and target quantiles
        self.n_quantiles = n_quantiles
        self.kappa = kappa
        # K = n_quantiles_policy quantile fractions to estimate the Q-values when selecting an action
        self.n_quantiles_policy = n_quantiles_policy
        self.cumulative_loss = 0

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer):
        for _ in range(int(max(self.update_to_data, 1))):
            # if update_to_data < 1, only perform one update if step = 0 [1 / self.update_to_data]
            if self.update_to_data < 1 and step % (1 / self.update_to_data) != 0:
                return None
            batch_samples, (sample_keys, importance_weights) = replay_buffer.sample()
            self.key, key = jax.random.split(self.key)

            self.params, self.optimizer_state, per_sample_loss = self.learn_on_batch(
                self.params, self.target_params, self.optimizer_state, batch_samples, importance_weights, key
            )

            replay_buffer.update(sample_keys, per_sample_loss)

            self.cumulative_loss += per_sample_loss.mean()

    def update_target_params(self, step: int):
        if step % self.target_update_period == 0:
            self.target_params = self.params.copy()

            self.logs = {
                "n_training_steps": step,
                "loss": self.cumulative_loss / (self.target_update_period * self.update_to_data),
            }
            self.cumulative_loss = 0

    @partial(jax.jit, static_argnames="self")
    def learn_on_batch(
        self, params: FrozenDict, params_target: FrozenDict, optimizer_state, batch_samples, importance_weights, key
    ):
        grad_loss, per_sample_loss = jax.grad(self.loss_on_batch, has_aux=True)(
            params, params_target, batch_samples, importance_weights, key
        )
        updates, optimizer_state = self.optimizer.update(grad_loss, optimizer_state)
        params = optax.apply_updates(params, updates)

        return params, optimizer_state, per_sample_loss

    def loss_on_batch(self, params: FrozenDict, params_target: FrozenDict, samples, importance_weights, key):
        # each sample gets its own quantile fractions
        keys = jax.random.split(key, importance_weights.shape[0])
        losses, per_sample_loss = jax.vmap(self.loss, in_axes=(None, None, 0, 0, 0))(
            params, params_target, samples, importance_weights, keys
        )
        return losses.mean(), per_sample_loss

    def loss(self, params: FrozenDict, params_target: FrozenDict, sample: ReplayElement, importance_weight, key):
        # computes the loss for a single sample
        key_taus, key_target = jax.random.split(key)
        taus = jax.random.uniform(key_taus, (self.n_quantiles,))

        quantiles = self.network.apply(params, sample.state, taus)[:, sample.action]  # (N,)
        target = jax.lax.stop_gradient(self.compute_target(params_target, sample, key_target))  # (N',)

        loss = self.quantile_huber_loss(quantiles, taus, target)
        return importance_weight * loss, loss

    def compute_target(self, params: FrozenDict, sample: ReplayElement, key):
        # computes the target quantiles for a single sample
        # K quantile fractions to select the next action and N' independent ones to evaluate it, in a single forward pass
        taus = jax.random.uniform(key, (self.n_quantiles_policy + self.n_quantiles,))
        next_quantiles = self.network.apply(params, sample.next_state, taus)  # (K + N', n_actions)
        best_action = jnp.argmax(next_quantiles[: self.n_quantiles_policy].mean(axis=0))
        next_quantiles = next_quantiles[self.n_quantiles_policy :]  # (N', n_actions)

        return (
            sample.reward
            + (1 - sample.is_terminal) * (self.gamma**self.update_horizon) * next_quantiles[:, best_action]
        )

    def quantile_huber_loss(self, quantiles, taus, target):
        # pairwise TD-errors between the target quantiles (N') and the predicted quantiles (N): (N, N')
        td_errors = target[None, :] - quantiles[:, None]
        huber_loss = optax.huber_loss(td_errors, delta=self.kappa)
        # asymmetric weighting |tau - 1{td_error < 0}|
        quantile_huber_loss = jnp.abs(taus[:, None] - (td_errors < 0)) * huber_loss / self.kappa

        # average over the target quantiles and sum over the predicted quantiles
        return quantile_huber_loss.mean(axis=1).sum()

    @partial(jax.jit, static_argnames="self")
    def best_action(self, params: FrozenDict, state: jnp.ndarray, key: jax.random.PRNGKey):
        # computes the best action for a single state, with K random quantile fractions
        taus = jax.random.uniform(key, (self.n_quantiles_policy,))
        return jnp.argmax(self.network.apply(params, state, taus).mean(axis=0))

    def get_model(self):
        return {"params": self.params}
