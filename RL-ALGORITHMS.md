# Advanced Reinforcement Learning Algorithms for SnowFight

This document outlines several reinforcement learning algorithms that could be implemented for the SnowFight environment, along with practical implementation plans.

## Table of Contents

1. [DQN Variants](#dqn-variants)
   - [Double DQN](#double-dqn)
   - [Dueling DQN](#dueling-dqn)
   - [Prioritized Experience Replay](#prioritized-experience-replay)
   - [Noisy Networks](#noisy-networks)

2. [Policy Gradient Methods](#policy-gradient-methods)
   - [REINFORCE](#reinforce)
   - [Advantage Actor-Critic (A2C)](#advantage-actor-critic-a2c)
   - [Proximal Policy Optimization (PPO)](#proximal-policy-optimization-ppo)

3. [Advanced Methods](#advanced-methods)
   - [Soft Actor-Critic (SAC)](#soft-actor-critic-sac)
   - [Twin Delayed DDPG (TD3)](#twin-delayed-ddpg-td3)
   - [Rainbow DQN](#rainbow-dqn)

4. [Implementation Plans](#implementation-plans)
   - [Double DQN Implementation](#double-dqn-implementation)
   - [PPO Implementation](#ppo-implementation)
   - [Rainbow DQN Implementation](#rainbow-dqn-implementation)

## DQN Variants

### Double DQN

**How it works:**
Double DQN addresses the overestimation bias in standard DQN. In the Q-learning update, it uses one network to select the best action and another to evaluate it:

$$Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma Q(s',\text{argmax}_{a'}Q(s',a')) - Q(s,a)]$$

Instead of:
$$Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma\max_{a'}Q(s',a') - Q(s,a)]$$

**Advantages:**
- Reduces overestimation of Q-values
- More stable learning
- Often achieves better policies with the same amount of data

### Dueling DQN

**How it works:**
Dueling DQN uses a neural network architecture that explicitly separates the representation of state values and action advantages:

1. The network splits into two streams after the feature extraction layers
2. One stream estimates the state value function $V(s)$
3. The other stream estimates the advantage function $A(s,a)$
4. These are combined to produce Q-values: $Q(s,a) = V(s) + (A(s,a) - \text{mean}(A(s,a')))$

**Advantages:**
- Better policy evaluation in states where actions don't affect the environment much
- More robust learning of state values
- Faster convergence on many tasks

### Prioritized Experience Replay

**How it works:**
Instead of sampling experiences uniformly from the replay buffer, prioritized experience replay samples transitions with probability proportional to their TD error:

1. Compute priority for each transition: $p_i = |\delta_i| + \varepsilon$ (where $\delta_i$ is the TD error)
2. Compute sampling probability: $P(i) = p_i^{\alpha} / \sum_j p_j^{\alpha}$
3. Use importance sampling weights to correct the bias: $w_i = (1/N \cdot 1/P(i))^{\beta}$

**Advantages:**
- More efficient learning by focusing on unexpected or informative transitions
- Often achieves better sample efficiency
- Can learn rare but important experiences faster

### Noisy Networks

**How it works:**
Noisy Networks replace the ε-greedy exploration with parametric noise added to the weights of the network:

1. Replace linear layers with noisy layers: $y = (\mu_w + \sigma_w \odot \varepsilon_w)x + (\mu_b + \sigma_b \odot \varepsilon_b)$
2. The noise parameters (ε) are sampled from a distribution and trained along with the network
3. This creates state-dependent exploration that adapts over time

**Advantages:**
- More intelligent, state-dependent exploration
- No need for manually tuned exploration schedules
- Often performs better in environments with partial observability

## Policy Gradient Methods

### REINFORCE

**How it works:**
REINFORCE directly optimizes the policy without using a value function:

1. The agent collects a trajectory by following the current policy
2. After each episode, it computes the returns (sum of rewards) for each timestep
3. The policy network parameters are updated to increase the probability of actions that led to higher returns

$$\theta \leftarrow \theta + \alpha \sum_t \nabla_{\theta} \log \pi_{\theta}(a_t|s_t) G_t$$

**Advantages:**
- Can learn stochastic policies directly
- Works well in environments with continuous action spaces
- Conceptually simple

### Advantage Actor-Critic (A2C)

**How it works:**
A2C combines policy gradients with value function estimation:

1. The "Actor" network learns the policy $\pi(a|s)$
2. The "Critic" network estimates the value function $V(s)$
3. The advantage function $A(s,a) = Q(s,a) - V(s)$ is estimated using the critic
4. The actor is updated using policy gradients with advantage estimates

$$\theta \leftarrow \theta + \alpha \sum_t \nabla_{\theta} \log \pi_{\theta}(a_t|s_t) A(s_t, a_t)$$

**Advantages:**
- Reduced variance compared to REINFORCE
- Can learn while collecting experience (on-policy)
- Works well for continuous action spaces

### Proximal Policy Optimization (PPO)

**How it works:**
PPO is a policy gradient method that uses a clipped objective function to prevent too large policy updates:

1. Collect trajectories under the current policy
2. Compute advantage estimates $A(s,a)$
3. Update policy with clipped objective:
   $$L(\theta) = \mathbb{E}[\min(r_t(\theta)A_t, \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon)A_t)]$$
   where $r_t(\theta) = \pi_{\theta}(a_t|s_t) / \pi_{\theta_{\text{old}}}(a_t|s_t)$

**Advantages:**
- More stable learning than other policy gradient methods
- Good sample efficiency
- Simpler to implement and tune than TRPO
- State-of-the-art performance on many tasks

## Advanced Methods

### Soft Actor-Critic (SAC)

**How it works:**
SAC is an off-policy actor-critic algorithm that incorporates entropy maximization:

1. Learn a policy $\pi(a|s)$ (actor) and Q-function $Q(s,a)$ (critic)
2. The policy objective includes both maximizing expected return and entropy:
   $$\pi^* = \text{argmax}_{\pi} \mathbb{E}_{\pi}[\sum_t (r_t + \alpha H(\pi(\cdot|s_t)))]$$
3. Uses two Q-networks to reduce overestimation bias

**Advantages:**
- Excellent sample efficiency as an off-policy algorithm
- Built-in exploration through entropy maximization
- Robust performance across different hyperparameter settings
- Works well for continuous action spaces

### Twin Delayed DDPG (TD3)

**How it works:**
TD3 improves on DDPG (Deep Deterministic Policy Gradient) with three techniques:

1. Clipped Double Q-learning: Uses two Q-networks and takes the minimum of their predictions
2. Delayed Policy Updates: Updates the policy less frequently than the Q-function
3. Target Policy Smoothing: Adds noise to the target action to make it harder for the policy to exploit Q-function errors

**Advantages:**
- Addresses overestimation bias in actor-critic methods
- More stable learning than DDPG
- Effective in continuous control tasks

### Rainbow DQN

**How it works:**
Rainbow DQN combines multiple DQN improvements into a single algorithm:

1. Double Q-learning
2. Prioritized experience replay
3. Dueling networks
4. Multi-step learning
5. Distributional RL (learning a distribution of returns)
6. Noisy networks

**Advantages:**
- State-of-the-art performance among value-based methods
- Combines the strengths of multiple algorithms
- Robust across different environments

## Implementation Plans

### Double DQN Implementation

**Step 1: Modify the DQN Update Process**

Modify the `TrainModel` class in `snowfight_qtrain.py`:

```python
def run(self):
    # ... existing code ...
    
    # From the Q-learning update formula, we have:
    # Original DQN:
    # next_q_value = reward + gamma * max(next_q_values)
    
    # Double DQN modification:
    # Use online network to select action, target network to evaluate
    next_actions = tf.math.argmax(model(new_state), 1)  # Select using online network
    next_q_value = tf.gather(next_q_values, next_actions, axis=1)  # Evaluate using target network
    
    # ... rest of existing code ...
```

**Step 2: Adjust Hyperparameters**

You may want to adjust learning rates or exploration rates. Double DQN often performs better with slightly higher learning rates.

**Step 3: Testing and Comparing with Baseline**

Create a comparison framework to evaluate Double DQN against the original DQN:

```python
# In a new script compare_algorithms.py
import matplotlib.pyplot as plt

# Run experiments with original DQN
dqn_scores = run_experiment("DQN", episodes=1000)

# Run experiments with Double DQN
double_dqn_scores = run_experiment("DoubleDQN", episodes=1000)

# Plot results
plt.figure(figsize=(10, 6))
plt.plot(dqn_scores, label='DQN')
plt.plot(double_dqn_scores, label='Double DQN')
plt.xlabel('Episode')
plt.ylabel('Score')
plt.legend()
plt.savefig('dqn_vs_double_dqn.png')
```

### PPO Implementation

**Step 1: Create Policy and Value Networks**

Create a new file `snowfight_ppo.py`:

```python
import tensorflow as tf
from tensorflow.keras import layers

class PolicyNetwork(tf.keras.Model):
    def __init__(self, num_actions):
        super().__init__()
        self.dense1 = layers.Dense(128, activation='relu')
        self.dense2 = layers.Dense(128, activation='relu')
        self.policy_logits = layers.Dense(num_actions)
        
    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.policy_logits(x)
    
    def action_probabilities(self, states):
        return tf.nn.softmax(self.call(states))

class ValueNetwork(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.dense1 = layers.Dense(128, activation='relu')
        self.dense2 = layers.Dense(128, activation='relu')
        self.values = layers.Dense(1)
        
    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.values(x)
```

**Step 2: Implement PPO Training Loop**

```python
def ppo_train(env, policy_network, value_network, epochs=10, batch_size=64, clip_ratio=0.2):
    optimizer_policy = tf.keras.optimizers.Adam(learning_rate=3e-4)
    optimizer_value = tf.keras.optimizers.Adam(learning_rate=1e-3)
    
    # Collect trajectories
    states, actions, rewards, next_states, dones = collect_trajectories(env, policy_network)
    
    # Compute returns and advantages
    returns = compute_returns(rewards, dones, gamma=0.99)
    advantages = compute_advantages(returns, value_network, states)
    
    # Normalize advantages
    advantages = (advantages - tf.reduce_mean(advantages)) / (tf.math.reduce_std(advantages) + 1e-8)
    
    # Get old action probabilities
    old_action_probs = get_action_probabilities(policy_network, states, actions)
    
    for epoch in range(epochs):
        # Create mini-batches
        indices = np.random.permutation(len(states))
        
        for start in range(0, len(states), batch_size):
            end = start + batch_size
            if end > len(states):
                end = len(states)
            
            batch_indices = indices[start:end]
            
            with tf.GradientTape() as tape_policy:
                # Get current action probabilities
                current_action_probs = get_action_probabilities(policy_network, 
                                                             tf.gather(states, batch_indices), 
                                                             tf.gather(actions, batch_indices))
                
                # Compute ratio
                ratio = current_action_probs / tf.gather(old_action_probs, batch_indices)
                
                # Compute surrogate losses
                surrogate1 = ratio * tf.gather(advantages, batch_indices)
                surrogate2 = tf.clip_by_value(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * tf.gather(advantages, batch_indices)
                
                # Policy loss
                policy_loss = -tf.reduce_mean(tf.minimum(surrogate1, surrogate2))
                
            # Update policy network
            policy_gradients = tape_policy.gradient(policy_loss, policy_network.trainable_variables)
            optimizer_policy.apply_gradients(zip(policy_gradients, policy_network.trainable_variables))
            
            with tf.GradientTape() as tape_value:
                # Value loss
                value_pred = value_network(tf.gather(states, batch_indices))
                value_loss = tf.reduce_mean(tf.square(value_pred - tf.gather(returns, batch_indices)))
                
            # Update value network
            value_gradients = tape_value.gradient(value_loss, value_network.trainable_variables)
            optimizer_value.apply_gradients(zip(value_gradients, value_network.trainable_variables))
```

**Step 3: Add Helper Functions**

Implement the necessary helper functions for collecting trajectories, computing returns and advantages, etc.

```python
def collect_trajectories(env, policy_network, max_steps=1000):
    # Initialize lists to store trajectory
    states, actions, rewards, next_states, dones = [], [], [], [], []
    
    state = env.reset()[0]
    done = False
    
    for _ in range(max_steps):
        # Get action probabilities and sample action
        action_probs = policy_network.action_probabilities(np.expand_dims(state, axis=0))[0].numpy()
        action = np.random.choice(len(action_probs), p=action_probs)
        
        # Take step in environment
        next_state, reward, done, _, info = env.step(action)
        
        # Store trajectory
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state)
        dones.append(done)
        
        state = next_state
        
        if done:
            break
            
    return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

def compute_returns(rewards, dones, gamma=0.99):
    returns = np.zeros_like(rewards)
    running_sum = 0
    
    for t in reversed(range(len(rewards))):
        if dones[t]:
            running_sum = 0
        running_sum = rewards[t] + gamma * running_sum
        returns[t] = running_sum
        
    return returns

def compute_advantages(returns, value_network, states):
    values = value_network(states).numpy().flatten()
    return returns - values

def get_action_probabilities(policy_network, states, actions):
    action_probs = policy_network.action_probabilities(states)
    action_masks = tf.one_hot(actions, action_probs.shape[1])
    return tf.reduce_sum(action_probs * action_masks, axis=1)
```

**Step 4: Create Main Training Loop**

```python
def main():
    # Create environment
    env = gym.make('gym_snowfight/SnowFight', render_mode=args.mode, size=args.size,
               window_size=args.window_size, max_enemies=args.enemies)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=args.max_steps)
    env = CompactifyMore(env)
    
    # Create networks
    policy_network = PolicyNetwork(env.action_space.n)
    value_network = ValueNetwork()
    
    # Training loop
    for episode in range(args.episodes):
        ppo_train(env, policy_network, value_network)
        
        # Evaluate agent
        if episode % 10 == 0:
            evaluate_agent(env, policy_network, num_episodes=5)
            
    # Save model
    policy_network.save_weights('models/ppo_policy')
    value_network.save_weights('models/ppo_value')
    
if __name__ == "__main__":
    main()
```

### Rainbow DQN Implementation

**Step 1: Implement Prioritized Experience Replay**

Modify the existing `ExperienceReplay` class in `qlibrary.py`:

```python
class PrioritizedExperienceReplay:
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_increment=0.001, epsilon=1e-6):
        self.capacity = capacity
        self.alpha = alpha  # How much prioritization to use (0 = uniform, 1 = full prioritization)
        self.beta = beta    # Importance sampling weight (0 = no correction, 1 = full correction)
        self.beta_increment = beta_increment  # Annealing the importance sampling
        self.epsilon = epsilon  # Small constant to avoid zero priority
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.position = 0
        self.size = 0
        
    def __len__(self):
        return self.size
        
    def append(self, experience):
        max_priority = np.max(self.priorities) if self.size > 0 else 1.0
        
        if self.size < self.capacity:
            self.buffer.append(experience)
            self.size += 1
        else:
            self.buffer[self.position] = experience
            
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size):
        if self.size < batch_size:
            indices = np.random.choice(self.size, batch_size, replace=True)
        else:
            priorities = self.priorities[:self.size]
            probabilities = priorities ** self.alpha
            probabilities /= np.sum(probabilities)
            
            indices = np.random.choice(self.size, batch_size, p=probabilities, replace=False)
            
        # Compute importance sampling weights
        weights = (self.size * probabilities[indices]) ** -self.beta
        weights /= np.max(weights)  # Normalize for stability
        
        self.beta = min(1.0, self.beta + self.beta_increment)  # Anneal beta
        
        states, actions, rewards, dones, next_states = zip(*[self.buffer[idx] for idx in indices])
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.uint8),
            np.array(next_states),
            indices,
            np.array(weights, dtype=np.float32)
        )
        
    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + self.epsilon
```

**Step 2: Implement Dueling Network Architecture**

Create a new network architecture in `snowfight_rainbow.py`:

```python
def build_dueling_network(input_shape, num_actions):
    input_layer = tf.keras.Input(shape=input_shape)
    x = layers.Reshape((-1,))(input_layer)
    
    # Shared feature network
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dense(128, activation='relu')(x)
    
    # Value stream
    value_stream = layers.Dense(64, activation='relu')(x)
    value = layers.Dense(1)(value_stream)
    
    # Advantage stream
    advantage_stream = layers.Dense(64, activation='relu')(x)
    advantage = layers.Dense(num_actions)(advantage_stream)
    
    # Combine value and advantage streams
    q_values = value + (advantage - tf.reduce_mean(advantage, axis=1, keepdims=True))
    
    return tf.keras.Model(inputs=input_layer, outputs=q_values)
```

**Step 3: Implement Double Q-learning**

In the training loop:

```python
# Get next q-values from target network
next_q_values = target_network(next_states)

# Select actions using online network (Double DQN)
next_actions = tf.argmax(online_network(next_states), axis=1)

# Get Q-values for selected actions from target network
next_q_value = tf.gather_nd(
    next_q_values,
    tf.stack([tf.range(batch_size, dtype=tf.int32), next_actions], axis=1)
)
```

**Step 4: Implement N-step Returns**

Add n-step returns calculation:

```python
def compute_n_step_returns(rewards, next_q_values, dones, gamma=0.99, n_steps=3):
    n_step_returns = np.zeros_like(rewards)
    
    for i in range(len(rewards)):
        G = 0
        for j in range(n_steps):
            if i + j < len(rewards):
                G += (gamma ** j) * rewards[i + j]
                if dones[i + j]:
                    break
            else:
                break
        
        if i + n_steps < len(rewards) and not dones[i + n_steps - 1]:
            G += (gamma ** n_steps) * next_q_values[i + n_steps]
            
        n_step_returns[i] = G
        
    return n_step_returns
```

**Step 5: Implement Noisy Networks**

Create a Noisy Dense layer:

```python
class NoisyDense(layers.Layer):
    def __init__(self, units, activation=None, sigma_init=0.5):
        super().__init__()
        self.units = units
        self.activation = activation
        self.sigma_init = sigma_init
        
    def build(self, input_shape):
        self.input_dim = input_shape[-1]
        
        # Initialize mu weights
        mu_init = tf.random_uniform_initializer(minval=-1/np.sqrt(self.input_dim), maxval=1/np.sqrt(self.input_dim))
        self.mu_w = self.add_weight(
            'mu_w',
            shape=[self.input_dim, self.units],
            initializer=mu_init,
            trainable=True
        )
        self.mu_b = self.add_weight(
            'mu_b',
            shape=[self.units],
            initializer=mu_init,
            trainable=True
        )
        
        # Initialize sigma weights
        sigma_init = tf.constant_initializer(self.sigma_init / np.sqrt(self.input_dim))
        self.sigma_w = self.add_weight(
            'sigma_w',
            shape=[self.input_dim, self.units],
            initializer=sigma_init,
            trainable=True
        )
        self.sigma_b = self.add_weight(
            'sigma_b',
            shape=[self.units],
            initializer=sigma_init,
            trainable=True
        )
        
    def call(self, inputs):
        # Sample noise
        epsilon_w = tf.random.normal([self.input_dim, self.units])
        epsilon_b = tf.random.normal([self.units])
        
        # Compute weights
        w = self.mu_w + self.sigma_w * epsilon_w
        b = self.mu_b + self.sigma_b * epsilon_b
        
        # Linear transformation
        output = tf.matmul(inputs, w) + b
        
        if self.activation is not None:
            output = self.activation(output)
            
        return output
```

**Step 6: Put it All Together**

Combine all these elements into a single Rainbow DQN implementation:

```python
def rainbow_train(env, online_network, target_network, buffer, optimizer, num_episodes=1000, batch_size=64, gamma=0.99, update_target_every=100):
    for episode in range(num_episodes):
        state = env.reset()[0]
        done = False
        total_reward = 0
        
        while not done:
            # Select action using epsilon-greedy or just from the policy for evaluation
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                q_values = online_network(np.expand_dims(state, axis=0))[0].numpy()
                action = np.argmax(q_values)
                
            # Take step in environment
            next_state, reward, done, truncated, info = env.step(action)
            done = done or truncated
            
            # Store experience
            buffer.append((state, action, reward, done, next_state))
            
            # Update state and accumulate reward
            state = next_state
            total_reward += reward
            
            # Train if buffer has enough samples
            if len(buffer) >= batch_size:
                states, actions, rewards, dones, next_states, indices, weights = buffer.sample(batch_size)
                
                # Compute n-step returns
                next_q_values = target_network(next_states).numpy()
                n_step_returns = compute_n_step_returns(rewards, np.max(next_q_values, axis=1), dones)
                
                with tf.GradientTape() as tape:
                    # Forward pass of online network
                    q_values = online_network(states)
                    
                    # Get Q-values for chosen actions
                    q_values_for_actions = tf.gather_nd(
                        q_values,
                        tf.stack([tf.range(batch_size, dtype=tf.int32), actions], axis=1)
                    )
                    
                    # Compute Double DQN target
                    online_next_q_values = online_network(next_states)
                    next_actions = tf.argmax(online_next_q_values, axis=1, output_type=tf.int32)
                    next_q_values = target_network(next_states)
                    next_q_values_for_actions = tf.gather_nd(
                        next_q_values,
                        tf.stack([tf.range(batch_size, dtype=tf.int32), next_actions], axis=1)
                    )
                    
                    targets = rewards + gamma * next_q_values_for_actions * (1 - dones)
                    
                    # Compute loss with importance sampling weights
                    td_errors = targets - q_values_for_actions
                    loss = tf.reduce_mean(weights * tf.square(td_errors))
                    
                # Compute gradients and update network
                gradients = tape.gradient(loss, online_network.trainable_variables)
                optimizer.apply_gradients(zip(gradients, online_network.trainable_variables))
                
                # Update priorities in buffer
                buffer.update_priorities(indices, td_errors.numpy())
                
        # Periodically update target network
        if episode % update_target_every == 0:
            target_network.set_weights(online_network.get_weights())
            
        print(f"Episode {episode}, Total Reward: {total_reward}")
```

**Step 7: Create Main Training Function**

```python
def main():
    # Create environment
    env = gym.make('gym_snowfight/SnowFight', render_mode=args.mode, size=args.size,
               window_size=args.window_size, max_enemies=args.enemies)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=args.max_steps)
    env = CompactifyMore(env)
    
    # Create networks
    input_shape = env.observation_space.shape
    num_actions = env.action_space.n
    
    online_network = build_rainbow_network(input_shape, num_actions)
    target_network = build_rainbow_network(input_shape, num_actions)
    target_network.set_weights(online_network.get_weights())
    
    # Create replay buffer
    buffer = PrioritizedExperienceReplay(capacity=10000)
    
    # Create optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    
    # Train Rainbow DQN
    rainbow_train(env, online_network, target_network, buffer, optimizer)
    
    # Save model
    online_network.save_weights('models/rainbow_dqn')
    
if __name__ == "__main__":
    main()
```

## Comparison and Selection Guidelines

When choosing an algorithm for SnowFight, consider:

1. **Problem Characteristics**:
   - Discrete action space (6 actions)
   - Partial observability (limited view of enemies)
   - Delayed rewards (shooting now may kill an enemy later)

2. **Algorithm Strengths**:
   - For sample efficiency: SAC, Rainbow DQN
   - For stability: PPO
   - For exploration in complex environments: Noisy Networks

3. **Implementation Complexity**:
   - Easiest: Double DQN
   - Moderate: PPO
   - Most complex: Rainbow DQN, SAC

4. **Recommended Path**:
   1. Start with Double DQN as a simple upgrade from the current implementation
   2. Move to PPO for a fundamentally different approach with stability benefits
   3. Implement Rainbow DQN or SAC for state-of-the-art performance

Each algorithm will require tuning hyperparameters for the SnowFight environment's specific characteristics. 