
import os
import csv

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from environment.rocket import RocketLandingEnv

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

env = Monitor(RocketLandingEnv(), filename="results/training")

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    verbose=1,
    seed=42,
)

print("Training PPO on the updated rocket environment...")

model.learn(total_timesteps=1_000_000)

model.save("models/rocket_ppo")

print("Training complete!")
print("Saved: models/rocket_ppo.zip")

env.close()

# Combine recorded episode rewards into a simple CSV file
monitor_file = "results/training.monitor.csv"

with open(monitor_file, "r", newline="") as source:
    lines = source.readlines()

with open("results/rewards.csv", "w", newline="") as target:
    writer = csv.writer(target)
    writer.writerow(["episode", "reward", "length"])

    episode_number = 0

    for line in lines:
        if line.startswith("#") or not line.strip():
            continue

        row = next(csv.reader([line]))

        if len(row) >= 3:
            episode_number += 1
            writer.writerow([
                episode_number,
                row[0],
                row[1],
            ])

print("Episode rewards saved to results/rewards.csv")