# %%import random
import numpy as np
import random
from collections import Counter
import keras
import tensorflow as tf

print(keras.__version__)
print(tf.__version__)
from tensorflow.keras.models import Sequential
print()
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam

# %%


# %%
def newGame():
    return [-1] * 13


# %%
def rollDice(dice, reroll):
    for e in reroll:
        dice[e] = random.randint(1, 6)
    return dice


# %%
"""
0: Aces
1: Twos
2: Threes
3: Fours
4: Fives
5: Sixes
6: Three of a Kind
7: Four of a Kind
8: Full House
9: Small Straight
10: Large Straight
11: Yahtzee
12: Chance
13: Yahtzee Plus
"""
# def allowed(roll, indecies):
#     arr = []
#     for i in range(6):
#         if i+1 in roll:
#             arr += i


def updateScore(roll, index, scorecard):
    cnt = Counter(roll)
    if scorecard[index] != -1:  # If already scored or scratched, don't overwrite
        return scorecard

    if index < 6:
        scorecard[index] = cnt[index + 1] * (index + 1)
    elif index == 6:
        scorecard[index] = sum(roll) if max(cnt.values()) >= 3 else 0
    elif index == 7:
        scorecard[index] = sum(roll) if max(cnt.values()) >= 4 else 0
    elif index == 8:
        scorecard[index] = 25 if set(cnt.values()) == {2, 3} else 0
    elif index == 9:
        straights = [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]
        straight = any(all(j in roll for j in s) for s in straights)
        scorecard[index] = 30 if straight else 0
    elif index == 10:
        scorecard[index] = 40 if max(set(roll)) - min(set(roll)) == 4 else 0
    elif index == 11:
        if len(set(roll)) == 1:
            if scorecard[index] == 0:  # If Yahtzee has been scratched
                scorecard[index] = 0
            elif scorecard[index] == -1:  # First Yahtzee
                scorecard[index] = 50
            else:  # Additional Yahtzee beyond the first
                scorecard[index] += 100
        else:
            scorecard[index] = 0
    elif index == 12:
        scorecard[index] = sum(roll)

    return scorecard


# %%
def calculateScore(scorecard):
    upper = sum(scorecard[i] for i in range(6) if scorecard[i] != -1)
    total = sum(val for val in scorecard if val != -1)

    # If upper section scores at least 63 points, bonus of 35 points is added
    if upper >= 63:  # Assuming index 6 is for the bonus
        total += 35

    return total


# %%
def build_model(input_size, reroll_action_size, score_action_size):
    model = Sequential()
    model.add(Flatten(input_shape=(1, input_size)))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(reroll_action_size + score_action_size, activation="linear"))
    model.compile(loss="mse", optimizer=Adam())
    return model


# %%
class ReplayMemory:
    def __init__(self, capacity):
        self.capacity = capacity
        self.memory = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.memory) < self.capacity:
            self.memory.append(None)
        self.memory[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


# %%
def get_state(dice_roll, scorecard, rerolls_left):
    """
    Return the state given the dice roll, scorecard, and rerolls left.
    """
    return dice_roll + scorecard + [rerolls_left]


def possible_reroll_actions():
    return [[int(j) for j in format(i, "05b")] for i in range(32)]


def possible_score_actions(scorecard):
    out = [i for i, score in enumerate(scorecard) if score == -1]
    if scorecard[11] != 0:
        out.append(11)
    return out


# %%
def choose_action(model, state, epsilon, possible_actions, action_type="reroll"):
    if np.random.rand() < epsilon:
        return np.random.choice(range(len(possible_actions)))  # Return an integer index

    state = np.array(state).reshape(1, 1, -1)
    q_values = model.predict(state, verbose=0)[0]

    if action_type == "reroll":
        possible_action_indices = list(range(32))
    elif action_type == "score":
        possible_action_indices = list(
            range(32, 32 + 13)
        )  # Since there are 13 score actions

    # Mask invalid actions by setting their q-values to a large negative number
    masked_q_values = [
        -1e10 if i not in possible_action_indices else val
        for i, val in enumerate(q_values)
    ]

    # Get the index of the highest Q-value in the masked list
    best_action_index = np.argmax(masked_q_values)

    if action_type == "score":
        # Convert this index to one that maps to the possible_actions list
        best_action_index = best_action_index - 32

    if best_action_index >= len(possible_actions):
        # This is a safety check to handle unforeseen issues and revert to a random choice if needed
        return np.random.choice(range(len(possible_actions)))

    return best_action_index


# %%
input_size = 19
reroll_action_size = 32  # from possible_reroll_actions
score_action_size = 13  # max possible actions from scorecard
model = build_model(input_size, reroll_action_size, score_action_size)


# %%
def play_game(model, epsilon, memory):
    scorecard = newGame()
    total_reward = 0  # initialize total reward

    while -1 in scorecard:
        old_score = calculateScore(scorecard)
        dice_roll = rollDice([0] * 5, [0, 1, 2, 3, 4])
        rerolls_left = 3

        for _ in range(3):  # Allow up to three rolls, as per Yahtzee rules
            state = get_state(dice_roll, scorecard, rerolls_left)
            possible_actions = possible_reroll_actions()
            action = choose_action(
                model, state, epsilon, possible_actions, action_type="reroll"
            )

            reroll_indices = [
                i for i, flag in enumerate(possible_actions[action]) if flag
            ]
            dice_roll = rollDice(dice_roll, reroll_indices)

            # Penalty for each reroll
            total_reward -= 2

        # After 3 rolls, decide score placement
        state = get_state(dice_roll, scorecard, rerolls_left)
        possible_actions = possible_score_actions(scorecard)

        action = choose_action(
            model, state, epsilon, possible_actions, action_type="score"
        )

        scorecard = updateScore(dice_roll, possible_actions[action], scorecard)
        new_score = calculateScore(scorecard)

        score_difference = new_score - old_score

        # Updated Reward structure
        if score_difference > 0:
            total_reward += score_difference
        elif score_difference == 0:
            total_reward -= 20  # Penalty for not increasing score

        next_state = get_state(dice_roll, scorecard, rerolls_left)
        done = -1 not in scorecard  # True if game is done, False otherwise

        memory.push(
            state, action, total_reward, next_state, done
        )  # push experience after every turn

    return total_reward


# %%
def train_model(
    model,
    memory,
    batch_size,
    gamma,
    num_episodes,
    epsilon_start=1.0,
    epsilon_end=0.1,
    epsilon_decay=0.995,
):
    episode_rewards = []
    epsilon = epsilon_start

    for episode in range(num_episodes):
        total_reward = play_game(model, epsilon, memory)
        episode_rewards.append(total_reward)

        # Update epsilon using decay rate
        epsilon = max(epsilon_end, epsilon_decay * epsilon)

        # Model update
        if len(memory) >= batch_size:
            experiences = memory.sample(batch_size)
            states, actions, rewards, next_states, dones = zip(*experiences)

            # Reshape states and next_states here
            states = np.array(states).reshape(-1, 1, input_size)
            next_states = np.array(next_states).reshape(-1, 1, input_size)

            q_values = model.predict(states, verbose=0)
            next_q_values = model.predict(next_states, verbose=0)
            targets = q_values.copy()

            for i, (action, reward, done) in enumerate(zip(actions, rewards, dones)):
                if done:
                    targets[i][action] = reward
                else:
                    targets[i][action] = reward + gamma * np.max(next_q_values[i])

            model.train_on_batch(states, targets)

        if episode % 10 == 0:
            print(
                f"Episode {episode}/{num_episodes} | Total Reward: {total_reward} | Epsilon: {epsilon}"
            )
    return episode_rewards


# %%
memory = ReplayMemory(10000)  # e.g., capacity of 10,000 experiences
batch_size = 128
gamma = 0.99  # discount factor

num_episodes = 1000
rewards = train_model(
    model, memory, batch_size, gamma, num_episodes, epsilon_decay=0.995
)
