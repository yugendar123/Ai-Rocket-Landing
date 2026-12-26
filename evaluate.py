
from environment.rocket import RocketLandingEnv
from controller import RocketController
env = RocketLandingEnv()

episodes = 20
successes = 0
crashes = 0
timeouts = 0
controller = RocketController(pad_center=env.pad_center)

for episode in range(episodes):
    observation, info = env.reset(seed=episode)
    total_reward = 0.0

    while True:
        action = controller.get_action(observation)

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

        if terminated or truncated:
            break

    if terminated and info.get("safe_landing", False):
        successes += 1
        result = "SAFE LANDING"
    elif terminated:
        crashes += 1
        result = "CRASH"
    else:
        timeouts += 1
        result = "TIMEOUT"

    print(
        f"Episode {episode + 1}: "
        f"{result}, reward={total_reward:.2f}"
    )

print("\n===== EVALUATION RESULTS =====")
print(f"Successful landings: {successes}/{episodes}")
print(f"Crashes: {crashes}/{episodes}")
print(f"Timeouts: {timeouts}/{episodes}")
print(f"Success rate: {successes / episodes * 100:.1f}%")

env.close()