import os
import sys
import json
import argparse

import numpy as np

if "SUMO_HOME" not in os.environ:
    _sumo_data = os.path.join(
        os.path.dirname(np.__file__), "..", "..", "sumo_data"
    )
    if os.path.isdir(_sumo_data):
        os.environ["SUMO_HOME"] = os.path.abspath(_sumo_data)

from sumo_env import SumoEnv
from dqn_agent import DQNAgent

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def plot_training_history(history_path: str, save_dir: str):
    if not HAS_MPL:
        print("[WARN] matplotlib not installed, skipping plots")
        return

    with open(history_path, "r") as f:
        h = json.load(f)

    episodes = list(range(1, len(h["episode_reward"]) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.plot(episodes, h["episode_reward"], alpha=0.6, linewidth=0.8)
    window = min(10, len(h["episode_reward"]))
    if window > 1:
        smooth = np.convolve(h["episode_reward"], np.ones(window) / window, mode="valid")
        ax.plot(range(window, len(h["episode_reward"]) + 1), smooth, color="red", linewidth=2, label=f"MA-{window}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Episode Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(episodes, h["episode_queue"], alpha=0.6, linewidth=0.8)
    if window > 1:
        smooth = np.convolve(h["episode_queue"], np.ones(window) / window, mode="valid")
        ax.plot(range(window, len(h["episode_queue"]) + 1), smooth, color="red", linewidth=2, label=f"MA-{window}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Queue Length")
    ax.set_title("Average Queue per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(episodes, h["epsilon"], color="green", linewidth=1.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Epsilon Decay")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(episodes, h["loss"], alpha=0.6, linewidth=0.8)
    if window > 1:
        smooth = np.convolve(h["loss"], np.ones(window) / window, mode="valid")
        ax.plot(range(window, len(h["loss"]) + 1), smooth, color="red", linewidth=2, label=f"MA-{window}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[INFO] Training curves saved to {plot_path}")


def evaluate(args):
    sumocfg = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "sumo_config",
        "intersection.sumocfg",
    )

    env = SumoEnv(
        sumocfg_path=sumocfg,
        tls_id="n1",
        max_steps=args.episode_steps,
        yellow_duration=4,
        green_duration=10,
        use_gui=args.gui,
    )

    state = env.reset()
    state_dim = env.state_dim
    action_dim = env.action_space_size

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        device=args.device,
    )

    if not os.path.exists(args.model_path):
        print(f"[ERROR] Model not found: {args.model_path}")
        env.close()
        return

    agent.load(args.model_path)
    agent.epsilon = 0.0

    total_reward = 0.0
    total_queue = 0.0
    steps = 0
    queue_history = []
    phase_history = []

    done = False
    while not done:
        action = agent.select_greedy_action(state)
        next_state, reward, done, info = env.step(action)
        state = next_state

        total_reward += reward
        total_queue += info["total_queue"]
        queue_history.append(info["total_queue"])
        phase_history.append(info["phase"])
        steps += 1

    avg_queue = total_queue / max(steps, 1)
    print(f"\n{'='*50}")
    print(f"Evaluation Results ({args.episode_steps} sim seconds)")
    print(f"{'='*50}")
    print(f"  Total Reward   : {total_reward:.2f}")
    print(f"  Avg Queue      : {avg_queue:.2f}")
    print(f"  Total Steps    : {steps}")
    print(f"{'='*50}")

    if HAS_MPL and args.plot:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        ax1.plot(queue_history, linewidth=0.5, alpha=0.7)
        ax1.set_ylabel("Total Queue Length")
        ax1.set_title("Queue Length Over Time")
        ax1.grid(True, alpha=0.3)

        ax2.plot(phase_history, linewidth=0.5, alpha=0.7, drawstyle="steps-post")
        ax2.set_ylabel("Traffic Light Phase")
        ax2.set_xlabel("Simulation Step")
        ax2.set_title("Phase Switching Over Time")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        eval_plot = os.path.join(os.path.dirname(args.model_path), "eval_result.png")
        plt.savefig(eval_plot, dpi=150)
        plt.close()
        print(f"[INFO] Evaluation plot saved to {eval_plot}")

    env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="DQN Traffic Light RL Evaluation")
    parser.add_argument("--model-path", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--episode-steps", type=int, default=3600)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-history", type=str, default=None,
                        help="Path to training_history.json to plot training curves")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.plot_history:
        save_dir = os.path.dirname(args.plot_history) or "."
        plot_training_history(args.plot_history, save_dir)
    else:
        evaluate(args)
