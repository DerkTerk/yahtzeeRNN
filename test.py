# %%
# %%
import random
import matplotlib.pyplot as plt
import numpy as np
import os
import gc
import sys
import pandas as pd
from collections import Counter, deque
import tensorflow as tf
from memory_profiler import profile
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam


# %%
def new_game():
    return np.array([-1] * 13)


# %%
def roll_dice(dice, reroll):
    for e in reroll:
        dice[e] = random.randint(1, 6)
    return np.array(dice)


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


def update_score(roll, index, copy):
    copy = copy.copy()
    cnt = Counter(roll)
    if copy[index] != -1:  # If already scored or scratched, don't overwrite
        return copy

    if index < 6:
        copy[index] = cnt[index + 1] * (index + 1)
    elif index == 6:
        copy[index] = sum(roll) if max(cnt.values()) >= 3 else 0
    elif index == 7:
        copy[index] = sum(roll) if max(cnt.values()) >= 4 else 0
    elif index == 8:
        copy[index] = 25 if set(cnt.values()) == {2, 3} else 0
    elif index == 9:
        straights = [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]
        straight = any(all(j in roll for j in s) for s in straights)
        copy[index] = 30 if straight else 0
    elif index == 10:
        copy[index] = 40 if max(set(roll)) - min(set(roll)) == 4 else 0
    elif index == 11:
        copy[index] = 50 if len(set(roll)) == 1 else 0
        # if len(set(roll)) == 1:
        # if scorecard[index] == 0:  # If Yahtzee has been scratched
        #     scorecard[index] = 0
        # elif scorecard[index] == -1:  # First Yahtzee
        #     scorecard[index] = 50
        # else:  # Additional Yahtzee beyond the first
        #     scorecard[index] += 100
        # else:
        #     scorecard[index] = 0
    elif index == 12:
        copy[index] = sum(roll)

    return copy


# %%
def calculate_score(scorecard):
    upper = sum(scorecard[i] for i in range(6) if scorecard[i] != -1)
    total = sum(val for val in scorecard if val != -1)

    # If upper section scores at least 63 points, bonus of 35 points is added
    if upper >= 63:
        total += 35

    return total


# %%
def maximize(roll, actions, scorecard):
    maxScore = 0
    maxIndex = 0
    for index in actions:
        if calculate_score(update_score(roll, index, scorecard)) > maxScore:
            maxIndex = index
    return maxIndex


# %%
def possible_score_actions(scorecard):
    return [i for i, score in enumerate(scorecard) if score == -1]


# %%
def take_turn_maximize(scorecard):
    dice_roll = roll_dice([0] * 5, [0, 1, 2, 3, 4])
    possible_choices = possible_score_actions(scorecard)
    maxIndex = maximize(dice_roll, possible_choices, scorecard)

    scorecard = update_score(dice_roll, maxIndex, scorecard)

    return scorecard


def take_turn_random(scorecard):
    dice_roll = roll_dice([0] * 5, [0, 1, 2, 3, 4])
    possible_choices = possible_score_actions(scorecard)
    randomIndex = np.random.choice(possible_choices)

    scorecard = update_score(dice_roll, randomIndex, scorecard)

    return scorecard


# %%
# highestScoreMax = 0
# highestScoreRand = 0
# maxScores = np.array([])
# randScores = np.array([])
# for _ in range(1000):
#     scorecard1 = new_game()
#     scorecard2 = new_game()
#     currentScore = 0

#     for _ in range(13):
#         scorecard1 = take_turn_maximize(scorecard1)
#         scorecard2 = take_turn_random(scorecard2)

#     maxScore = calculate_score(scorecard1)
#     randScore = calculate_score(scorecard2)

#     maxScores = np.append(maxScore, maxScores)
#     randScores = np.append(randScore, randScores)

#     if maxScore > highestScoreMax:
#         highestScoreMax = maxScore

#     if randScore > highestScoreRand:
#         highestScoreRand = randScore

# %%
# def build_model(input_shape, num_actions):
#     model = Sequential([
#         Flatten(input_shape=input_shape),
#         Dense(128, activation='relu'),
#         Dropout(0.2),  # Optional: Dropout for regularization
#         Dense(64, activation='relu'),
#         Dense(32, activation='relu'),
#         Dropout(0.2),  # Optional: Dropout for regularization
#         Dense(num_actions)  # No activation function here
#     ])
#     model.compile(optimizer=Adam(), loss='mse')
#     return model


# %%
def calculate_reward(scorecard, prev_scorecard, is_last_turn):
    # Standard score calculation
    score_diff = calculate_score(scorecard) - calculate_score(prev_scorecard)

    # Incremental rewards for filling slots
    filled_slots_increment = sum(sc != -1 for sc in scorecard) - sum(
        psc != -1 for psc in prev_scorecard
    )
    filled_slots_reward = filled_slots_increment * 5

    # Penalty for scratching (scoring zero in) a slot
    scratched_slot_penalty = sum(
        sc == 0 and psc == -1 for sc, psc in zip(scorecard, prev_scorecard)
    )
    scratched_penalty = scratched_slot_penalty * -10

    # Final reward combining the elements
    final_reward = score_diff + filled_slots_reward + scratched_penalty

    return final_reward


# %%
class DQNAgent:
    def __init__(
        self,
        num_actions,
        input_shape,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.999,
        epsilon_min=0.1,
        max_memory_size=1000000,
    ):
        self.optimizer = Adam()
        self.model = self.build_model(input_shape, num_actions)
        self.max_memory_size = max_memory_size
        self.memory = deque(maxlen=self.max_memory_size)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

    def build_model(self, input_shape, num_actions):
        model = Sequential(
            [
                Flatten(input_shape=input_shape),
                Dense(128, activation="relu"),
                Dropout(0.2),
                Dense(128, activation="relu"),
                Dropout(0.2),
                Dense(128, activation="relu"),
                Dropout(0.2),
                Dense(128, activation="relu"),
                Dropout(0.2),
                Dense(128, activation="relu"),
                Dropout(0.2),
                Dense(64, activation="relu"),
                Dense(num_actions),
            ]
        )
        model.compile(optimizer=self.optimizer, loss="mse")
        return model

    def save_model(self, filepath):
        self.model.save(filepath)

    def load_model(self, filepath):
        self.model = tf.keras.models.load_model(filepath)

    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def action(self, state):
        rerolls_taken = state[-1]

        # Exploration Mode
        if np.random.rand() <= self.epsilon:
            # If there are rerolls left and there's a 50% chance, choose a random reroll action
            if rerolls_taken < 2 and np.random.rand() < 0.7:
                reroll_pattern = random.choices(
                    [0, 1], k=5
                )  # A random combination of rerolls for the 5 dice
                reroll_action = 13 + int(
                    "".join(map(str, reroll_pattern)), 2
                )  # Convert to action index
                return reroll_action
            else:  # Choose a random scoring action
                return random.choice(possible_score_actions(state[0:13]))

        # Always predict the Q-values for all actions in exploitation mode.
        q_values = self.model.predict(np.expand_dims(state, axis=0), verbose=0)

        # Set the Q-values for invalid scoring actions to negative infinity.
        scorecard_mask = np.where(state[:13] != -1, -float("inf"), 0)

        # If there's no rerolls left, set the Q-values for all reroll actions to negative infinity.
        if rerolls_taken == 2:
            reroll_mask = -float("inf") * np.ones(45 - 13)
        else:
            reroll_mask = np.zeros(45 - 13)

        full_mask = np.concatenate((scorecard_mask, reroll_mask))
        masked_q_values = q_values + full_mask

        # Exploitation Mode: Return the action with the highest Q-value.
        return np.argmax(masked_q_values[0])

    def replay(self, batch_size=256):
        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)

        states, actions, rewards, next_states, dones = zip(*minibatch)
        states = tf.convert_to_tensor(states)
        actions = tf.convert_to_tensor(actions)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        next_states = tf.convert_to_tensor(next_states)
        dones = tf.convert_to_tensor(dones, dtype=tf.float32)

        with tf.GradientTape() as tape:
            target_q = rewards + (1 - dones) * self.gamma * tf.reduce_max(
                self.model(next_states), axis=1
            )
            current_q = tf.reduce_sum(
                self.model(states) * tf.one_hot(actions, depth=45), axis=1
            )
            loss = tf.reduce_mean(tf.square(target_q - current_q))

        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# %%
def moving_average(values, window):
    cumsum = np.cumsum(values)
    cumsum[window:] = cumsum[window:] - cumsum[:-window]
    return cumsum[window - 1 :] / window


# %%
def train_agent(agent, episodes=10000, csv_filename="training_metrics.csv"):
    topScore = 0
    # First, check if the CSV file already exists.
    # If it doesn't, create it with a header.
    if not os.path.exists(csv_filename):
        df = pd.DataFrame(
            columns=[
                "Episode",
                "Total Reward",
                "Total Score",
                "Epsilon",
                "Scorecard",
                "Memory Size",
            ]
        )
        df.to_csv(csv_filename, index=False)

    for episode in range(episodes):
        scorecard = new_game()
        prev_scorecard = scorecard.copy()
        total_reward = 0

        for _ in range(13):  # For each scorecard slot
            is_last_turn = _ == 12
            dice_roll = roll_dice([0] * 5, [0, 1, 2, 3, 4])
            rerolls_taken = 0
            done = False
            while not done:  # Allow up to 2 rerolls
                state = np.concatenate((scorecard, dice_roll, [rerolls_taken]))

                # Get an action, whether it's rerolling or scoring
                action = agent.action(state)

                if action < 13:
                    # Fill scorecard slot
                    scorecard = update_score(dice_roll, action, scorecard)
                    reward = calculate_reward(scorecard, prev_scorecard, is_last_turn)
                    prev_scorecard = scorecard.copy()
                    total_reward += reward
                    done = True
                else:
                    # Reroll dice
                    reroll_mask = [int(x) for x in list(bin(action - 13)[2:].zfill(5))]
                    dice_roll = roll_dice(
                        dice_roll, [i for i, val in enumerate(reroll_mask) if val == 1]
                    )
                    reward = 0
                    rerolls_taken += 1

                # Store experiences for the DQN
                next_state = np.concatenate((scorecard, dice_roll, [rerolls_taken]))
                agent.store(state, action, reward, next_state, done)

                # Check if the loop should be exited after storing the data
                if done:
                    break

        agent.replay()

        totalScore = calculate_score(scorecard)

        if episode % 10 == 0:
            # Appending the results to the CSV every 10 episodes
            new_row = pd.DataFrame(
                {
                    "Episode": [episode],
                    "Total Reward": [total_reward],
                    "Total Score": [totalScore],
                    "Epsilon": [agent.epsilon],
                    "Scorecard": [scorecard],
                    "Memory Size": [sys.getsizeof(agent.memory) / (1024 * 1024)],
                }
            )
            new_row.to_csv(csv_filename, mode="a", header=False, index=False)
            agent.save_model("yahtzeelearn.keras")

        if totalScore > topScore:
            print(f"New High Score of {totalScore} from scorecard {scorecard}")
            topScore = totalScore

    agent.save_model("yahtzeelearn.keras")


# %%
agent = DQNAgent(num_actions=45, input_shape=(19,))
agent.load_model("yahtzeelearn.keras")
# print(os.getpid())
train_agent(agent)
