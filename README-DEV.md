# SnowFight Developer Documentation

## Environment Overview

### Game Environment

The SnowFight environment is implemented as an OpenAI Gym environment where a player must survive by throwing snowballs at approaching enemies. The environment follows the standard Gym interface with observation, action, and reward components.

#### Environment Structure

- **Core Class**: `SnowFightEnv` in `gym-snowfight/gym_snowfight/envs/snowfight.py`
- **Registration**: Environment is registered as `'gym_snowfight/SnowFight'` in `gym-snowfight/gym_snowfight/__init__.py`
- **Rendering**: Uses PyGame for rendering the game state

#### Game Entities

1. **Player**: Controlled by either a human or an agent
   - Has position, health, facing direction, moving direction, speed, ammo, and strength
   - Implemented in `Player` class in `gym-snowfight/gym_snowfight/envs/blobs.py`

2. **Enemies (EvilBlobs)**: 
   - Has position, health, facing direction, moving direction, speed, and size
   - Can move toward the player or wander around
   - Implemented in `EvilBlob` class in `gym-snowfight/gym_snowfight/envs/blobs.py`

3. **Snowballs**: 
   - Has position, facing direction, and owner
   - Can be thrown by the player or enemies
   - Implemented in `Snowball` class in `gym-snowfight/gym_snowfight/envs/blobs.py`

#### Action Space

The environment has a discrete action space with 6 possible actions:
```python
self._action_to_direction = {
    0: (0, -1),  # left turn
    1: (0, +1),  # right turn
    2: (1, +1),  # accelerate
    3: (1, -1),  # decelerate
    4: (2, +1),  # shoot
    5: (2, -1)   # idle (do nothing)
}
```

#### Observation Space

The raw observation space is a Dictionary with complex nested structure:
```
{
    'player': [position_x, position_y, facing, health, moving_dir, speed, ammo, strength],
    'enemies': [(enemy1_data), (enemy2_data), ...],
    'snowballs': [(snowball1_data), (snowball2_data), ...]
}
```

However, this is typically transformed using wrappers:

- **Compactify**: Converts positions to polar coordinates (distance, angle) relative to the player and flattens the structure
- **CompactifyMore**: Further compactifies the observation space

#### Reward System

Rewards are given for:
- Hitting enemies with snowballs (+1)
- Being hit by enemies (-1)
- Killing enemies (+10) (on environment termination)
- Shooting in the direction of enemies (+1)
- Being idle (-0.1)
- Shooting (+0.1)

#### Game Termination

The game ends when:
- The player's health reaches 0 (player dies)
- All enemies are eliminated 
- Maximum steps are reached (when using TimeLimit wrapper)

### Controls and Human Play

For human play mode:
- Arrow keys for movement control
  - LEFT/RIGHT: Turn left/right
  - UP/DOWN: Speed up/slow down
- SPACE: Shoot snowballs

## Agent Architecture

### Deep Q-Network (DQN) Implementation

The agent is implemented as a Deep Q-Network in `snowfight-starter/snowfight_qtrain.py`.

#### Network Architecture

```python
model = Sequential([
    tf.keras.Input(shape=input_shape),
    Reshape((-1,)),
    Dense(128, activation='relu'),   
    Dense(128, activation='relu'),   
    Dense(num_classes)  # Output Q-values for each action
])
```

#### Training Approach

1. **Experience Replay**:
   - Uses a `ExperienceReplay` buffer to store and sample experiences
   - Stores best experiences based on rewards
   - Implemented in `qlibrary.py`

2. **Epsilon-Greedy Exploration**:
   - Starts with high epsilon (0.5) for exploration
   - Decays over time as performance improves
   - Minimum epsilon of 1e-7

3. **Target Network**:
   - Uses a separate target network to stabilize training
   - Updated periodically

4. **Learning Process**:
   - Minimizes the temporal difference error
   - Uses gradient descent with Adam optimizer
   - Learning rate of 0.0001

#### Hyperparameters

Key hyperparameters:
- Learning rate: 0.0001
- Discount factor (gamma): 0.995
- Epsilon decay: 0.99
- Buffer capacity: 8192
- Minimum buffer length before training: 512

### Multi-threaded Training

The training process uses threading to:
1. Collect experiences in parallel
2. Train the network in parallel
3. Evaluate the current best model

### Model Evaluation

The training process maintains the best model based on evaluation:
- Models are evaluated without epsilon-greedy exploration
- The best model is saved when a new high score is achieved
- Periodically tests the current model against the best model

## Key Implementation Details

### Observation Processing

1. The environment produces complex structured observations
2. Wrappers transform these to:
   - Convert positions to polar coordinates (distance and angle from player)
   - Sort enemies by distance
   - Flatten the structure into a 1D array

### Reward Shaping

Rewards are carefully shaped to encourage:
1. Survival (negative rewards for taking damage)
2. Active playing (penalty for idle actions)
3. Strategic shooting (reward for shooting in the direction of enemies)

### Notable Code Structure

1. `gym-snowfight/`: Contains the core environment
   - `envs/`: Environment implementation
      - `blobs.py`: Game entities
      - `snowfight.py`: Main environment
      - `observation.py`: Observation handling
   - `wrappers/`: Observation transformations

2. `snowfight-starter/`: Contains agent implementations
   - `snowfight_play_v1.py`: Human play interface
   - `snowfight_qtrain.py`: DQN training
   - `snowfight_qtest.py`: Testing trained agents
   - `qlibrary.py`: Experience replay implementation

## Potential Improvements

1. **State Representation**: 
   - Current state uses polar coordinates which may not be optimal
   - Consider using more sophisticated state representations like image-based input

2. **Neural Network Architecture**:
   - Consider using convolutional layers for spatial awareness
   - Experiment with attention mechanisms for handling variable numbers of enemies

3. **Learning Algorithm**:
   - Implement more advanced algorithms like Double DQN, Dueling DQN, or PPO
   - Add prioritized experience replay

4. **Reward Function**:
   - Fine-tune the reward function to better encourage long-term strategies
   - Add curriculum learning to gradually increase difficulty

5. **Multi-Agent Training**:
   - Implement self-play or competitive multi-agent training

## Setup Instructions for Development

1. Create and activate a virtual environment using uv:
```bash
uv venv .venv
source .venv/bin/activate # linux/mac
# .venv\Scripts\activate
```

2. Install dependencies:
```bash
uv pip install -e gym-snowfight
uv pip install -r requirements.txt
```

3. Run human play mode:
```bash
uv run snowfight-starter/snowfight_play_v1.py -m human
```

4. Train a DQN agent:
```bash
uv run snowfight-starter/snowfight_qtrain.py
```

5. Test a trained agent:
```bash
uv run snowfight-starter/snowfight_qtest.py -f [model_file]
```