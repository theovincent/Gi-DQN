import unittest
import numpy as np
import jax
import jax.numpy as jnp

from slimdqn.algorithms.iqn import IQN
from tests.utils import Generator


class TestIQN(unittest.TestCase):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.random_seed = np.random.randint(1000)
        self.key = jax.random.PRNGKey(self.random_seed)

        key_actions, key_quantiles, key_feature_1, key_feature_2, key_feature_3, key_feature_4 = jax.random.split(
            self.key, 6
        )
        self.observation_dim = (84, 84, 4)
        self.n_actions = int(jax.random.randint(key_actions, (), minval=2, maxval=10))
        self.n_quantiles = int(jax.random.randint(key_quantiles, (), minval=2, maxval=20))
        self.q = IQN(
            self.key,
            self.observation_dim,
            self.n_actions,
            [
                int(jax.random.randint(key_feature_1, (), minval=1, maxval=10)),
                int(jax.random.randint(key_feature_2, (), minval=1, maxval=10)),
                int(jax.random.randint(key_feature_3, (), minval=1, maxval=10)),
                int(jax.random.randint(key_feature_4, (), minval=1, maxval=10)),
            ],
            "impala",
            True,
            False,
            0.001,
            0.94,
            1,
            1,
            1,
            n_quantiles=self.n_quantiles,
            n_quantiles_policy=7,
        )

        self.generator = Generator(None, self.observation_dim, self.n_actions)

    def test_cos_embeddings(self) -> None:
        print(f"-------------- Random key {self.random_seed} --------------")
        # with tau = 0, all cos(pi * i * tau) = 1 for i = 1, ..., 64. With tau = 1, cos(pi * i) = (-1)^i.
        _, intermediates = self.q.network.apply(
            self.q.params,
            self.generator.state(self.key),
            jnp.array([0.0, 1.0]),
            capture_intermediates=lambda module, _: module.name == "tau_embedding",
            mutable=["intermediates"],
        )
        kernel = self.q.params["params"]["tau_embedding"]["kernel"]
        bias = self.q.params["params"]["tau_embedding"]["bias"]
        expected = jnp.stack([jnp.ones(64), (-1.0) ** jnp.arange(1, 65)]) @ kernel + bias
        computed = intermediates["intermediates"]["tau_embedding"]["__call__"][0]
        self.assertAlmostEqual(np.abs(expected - computed).max(), 0, places=4)

    def test_network_shape(self) -> None:
        print(f"-------------- Random key {self.random_seed} --------------")
        state = self.generator.state(self.key)
        taus = jax.random.uniform(self.key, (self.n_quantiles,))

        quantiles = self.q.network.apply(self.q.params, state, taus)

        self.assertEqual(quantiles.shape, (self.n_quantiles, self.n_actions))
        # each quantile fraction only influences its own quantiles
        quantiles_first = self.q.network.apply(self.q.params, state, taus[:1])
        self.assertAlmostEqual(np.abs(quantiles[:1] - quantiles_first).max(), 0, places=5)

    def test_compute_target(self) -> None:
        print(f"-------------- Random key {self.random_seed} --------------")
        sample = self.generator.sample(self.key)

        computed_target = self.q.compute_target(self.q.params, sample, self.key)

        # K quantile fractions for the action selection followed by N' for the evaluation
        taus = jax.random.uniform(self.key, (7 + self.n_quantiles,))
        policy_quantiles = self.q.network.apply(self.q.params, sample.next_state, taus[:7])
        next_quantiles = self.q.network.apply(self.q.params, sample.next_state, taus[7:])
        best_action = jnp.argmax(policy_quantiles.mean(axis=0))
        target = sample.reward + (1 - sample.is_terminal) * self.q.gamma * next_quantiles[:, best_action]

        self.assertEqual(computed_target.shape, (self.n_quantiles,))
        self.assertAlmostEqual(np.abs(target - computed_target).max(), 0, places=5)

    def test_loss(self) -> None:
        print(f"-------------- Random key {self.random_seed} --------------")
        sample = self.generator.sample(self.key)

        computed_loss = self.q.loss(self.q.params, self.q.params, sample, 1.0, self.key)[0]

        key_taus, key_target = jax.random.split(self.key)
        taus = np.array(jax.random.uniform(key_taus, (self.n_quantiles,)))
        quantiles = np.array(self.q.network.apply(self.q.params, sample.state, taus)[:, sample.action])
        target = np.array(self.q.compute_target(self.q.params, sample, key_target))

        loss = 0
        for i in range(self.n_quantiles):
            for j in range(self.n_quantiles):
                td_error = target[j] - quantiles[i]
                huber = 0.5 * td_error**2 if np.abs(td_error) <= 1 else np.abs(td_error) - 0.5
                loss += np.abs(taus[i] - (td_error < 0)) * huber / self.n_quantiles

        self.assertAlmostEqual(loss, computed_loss, places=4)

    def test_learn_on_batch(self) -> None:
        print(f"-------------- Random key {self.random_seed} --------------")
        generator = Generator(5, self.observation_dim, self.n_actions)
        samples = generator.samples(self.key)

        params, _, per_sample_loss = self.q.learn_on_batch(
            self.q.params, self.q.target_params, self.q.optimizer_state, samples, np.ones(5), self.key
        )

        self.assertEqual(per_sample_loss.shape, (5,))
        self.assertTrue(np.all(np.isfinite(per_sample_loss)))
        self.assertTrue(
            any(jax.tree.leaves(jax.tree.map(lambda x, y: bool(jnp.any(x != y)), params, self.q.params)))
        )

    def test_best_action(self):
        print(f"-------------- Random key {self.random_seed} --------------")
        state = self.generator.state(self.key)

        computed_best_action = self.q.best_action(self.q.params, state, self.key)

        quantiles = self.q.network.apply(self.q.params, state, jax.random.uniform(self.key, (7,)))
        best_action = jnp.argmax(quantiles.mean(axis=0))

        self.assertEqual(best_action, computed_best_action)
