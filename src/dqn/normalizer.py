import numpy as np


class RunningMeanStd:
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0] if len(x.shape) > 1 else 1
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count

    def normalize(self, x):
        return (x - self.mean) / np.sqrt(self.var + 1e-8)

    def denormalize(self, x):
        return x * np.sqrt(self.var + 1e-8) + self.mean


class StateNormalizer:
    def __init__(self, state_dim, use_standardization=True, use_clipping=True, clip_range=(-5, 5)):
        self.state_dim = state_dim
        self.use_standardization = use_standardization
        self.use_clipping = use_clipping
        self.clip_range = clip_range
        
        self.rms = RunningMeanStd(shape=(state_dim,))
        
        self.feature_ranges = {
            'delay': (0, 100),
            'utilization': (0, 100),
            'weight': (1, 100)
        }

    def min_max_normalize(self, value, min_val, max_val):
        return (value - min_val) / (max_val - min_val + 1e-8)

    def normalize_raw_features(self, link_states):
        features = []
        for link in link_states:
            delay_norm = self.min_max_normalize(
                link['delay'], 
                self.feature_ranges['delay'][0], 
                self.feature_ranges['delay'][1]
            )
            util_norm = self.min_max_normalize(
                link['utilization'], 
                self.feature_ranges['utilization'][0], 
                self.feature_ranges['utilization'][1]
            )
            weight_norm = self.min_max_normalize(
                link['weight'], 
                self.feature_ranges['weight'][0], 
                self.feature_ranges['weight'][1]
            )
            features.extend([delay_norm, util_norm, weight_norm])
        
        if len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))
        else:
            features = features[:self.state_dim]
            
        return np.array(features, dtype=np.float32)

    def update(self, state):
        if self.use_standardization:
            self.rms.update(state)

    def normalize(self, state, update_stats=False):
        if update_stats and self.use_standardization:
            self.update(state)
        
        if self.use_standardization:
            normalized_state = self.rms.normalize(state)
        else:
            normalized_state = state
        
        if self.use_clipping:
            normalized_state = np.clip(
                normalized_state, 
                self.clip_range[0], 
                self.clip_range[1]
            )
        
        return normalized_state.astype(np.float32)

    def get_stats(self):
        return {
            'mean': self.rms.mean.copy(),
            'var': self.rms.var.copy(),
            'count': self.rms.count
        }

    def load_stats(self, stats):
        self.rms.mean = stats['mean']
        self.rms.var = stats['var']
        self.rms.count = stats['count']
