import streamlit as st
from stable_baselines3 import PPO

from environment.rocket import RocketLandingEnv


st.set_page_config(page_title="Rocket Landing", layout="wide")
st.title("AI Rocket Landing")

episodes = st.slider("Episodes", min_value=1, max_value=50, value=10)
use_manual = st.checkbox("Use manual controller", value=False)

if st.button("Run evaluation"):
    env = RocketLandingEnv()
    model = None if use_manual else PPO.load("models/rocket_ppo")
    results = []

    for episode in range(episodes):
        observation, _ = env.reset(seed=episode)
        total_reward = 0.0

        while True:
            if use_manual:
                x, y, vx, vy, _ = observation
                x_error = env.pad_center - x

                if x_error > 1.0 and vx < 0.2:
                    horizontal_action = 3
                elif x_error < -1.0 and vx > -0.2:
                    horizontal_action = 2
                else:
                    horizontal_action = 0

                if y > 25:
                    target_vy = -1.0
                elif y > 10:
                    target_vy = -0.6
                elif y > 4:
                    target_vy = -0.3
                else:
                    target_vy = -0.1

                action = (
                    1
                    if vy < target_vy - 0.05
                    else horizontal_action
                    if abs(x_error) > 1.0 and abs(vx) > 0.15
                    else 0
                )
            else:
                action, _ = model.predict(observation, deterministic=True)

            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        result = (
            "Safe landing"
            if terminated and info.get("safe_landing", False)
            else info.get("reason", "Crash")
        )
        results.append(
            {
                "Episode": episode + 1,
                "Result": result,
                "Reward": round(total_reward, 2),
            }
        )

    env.close()
    st.dataframe(results, use_container_width=True)
    success_count = sum(row["Result"] == "Safe landing" for row in results)
    st.metric("Success rate", f"{success_count / episodes * 100:.1f}%")