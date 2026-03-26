"""
train.py - Train the Q-Learning agent and save results
"""
import numpy as np
import pickle, os, json
from environment import PacmanEnv
from agent import QLearningAgent

def train(episodes=500, print_every=50):
    env   = PacmanEnv()
    agent = QLearningAgent()

    rewards, lengths, epsilons, food_pcts = [], [], [], []

    for ep in range(1, episodes+1):
        state = env.reset()
        total_reward = 0

        while True:
            action = agent.select_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        rewards.append(total_reward)
        lengths.append(env.steps)
        epsilons.append(agent.epsilon)
        food_pcts.append(info["food"] / env.total_food * 100)

        if ep % print_every == 0:
            avg = np.mean(rewards[-50:])
            print(f"Ep {ep:>4}/{episodes}  Avg(50)={avg:>7.1f}  ε={agent.epsilon:.3f}  Food%={food_pcts[-1]:.1f}")

    agent.save("models/q_table.pkl")

    history = {
        "rewards":  rewards,
        "lengths":  lengths,
        "epsilons": epsilons,
        "food_pcts": food_pcts,
    }
    os.makedirs("models", exist_ok=True)
    with open("models/history.json", "w") as f:
        json.dump(history, f)

    print(f"\nDone! Q-table size: {len(agent.q_table)} states")
    return agent, history

if __name__ == "__main__":
    train(episodes=500)
