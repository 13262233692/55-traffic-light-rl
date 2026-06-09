import os
import sys
import json
import time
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


def train(args):
    os.makedirs(args.save_dir, exist_ok=True)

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
        use_gui=False,
    )

    state = env.reset()
    state_dim = env.state_dim
    action_dim = env.action_space_size

    print(f"[INFO] state_dim={state_dim}, action_dim={action_dim}")

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=args.lr,
        gamma=args.gamma,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=args.epsilon_decay,
        buffer_capacity=args.buffer_size,
        batch_size=args.batch_size,
        target_update_freq=args.target_update,
        hidden_dims=[128, 128, 64],
        device=args.device,
    )

    history = {
        "episode_reward": [],
        "episode_queue": [],
        "epsilon": [],
        "loss": [],
    }

    best_avg_queue = float("inf")

    for ep in range(1, args.num_episodes + 1):
        state = env.reset()
        ep_reward = 0.0
        ep_queue = 0.0
        ep_steps = 0
        ep_loss = 0.0
        loss_count = 0

        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            agent.store_transition(state, action, reward, next_state, float(done))
            loss = agent.train_step()

            state = next_state
            ep_reward += reward
            ep_queue += info["total_queue"]
            ep_steps += 1

            if loss > 0:
                ep_loss += loss
                loss_count += 1

        agent.decay_epsilon()

        avg_queue = ep_queue / max(ep_steps, 1)
        avg_loss = ep_loss / max(loss_count, 1)

        history["episode_reward"].append(ep_reward)
        history["episode_queue"].append(avg_queue)
        history["epsilon"].append(agent.epsilon)
        history["loss"].append(avg_loss)

        print(
            f"Episode {ep:4d}/{args.num_episodes} | "
            f"Reward: {ep_reward:8.2f} | "
            f"AvgQueue: {avg_queue:6.2f} | "
            f"Loss: {avg_loss:6.4f} | "
            f"Epsilon: {agent.epsilon:.4f}"
        )

        if avg_queue < best_avg_queue:
            best_avg_queue = avg_queue
            model_path = os.path.join(args.save_dir, "best_model.pth")
            agent.save(model_path)
            print(f"  -> Best model saved (avg_queue={best_avg_queue:.2f})")

        if ep % args.save_freq == 0:
            ckpt_path = os.path.join(args.save_dir, f"model_ep{ep}.pth")
            agent.save(ckpt_path)

    final_path = os.path.join(args.save_dir, "final_model.pth")
    agent.save(final_path)

    hist_path = os.path.join(args.save_dir, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n[INFO] Training complete. History saved to {hist_path}")
    env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="DQN Traffic Light RL Training")
    parser.add_argument("--num-episodes", type=int, default=100, help="Number of training episodes")
    parser.add_argument("--episode-steps", type=int, default=3600, help="Max steps per episode (sim seconds)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    parser.add_argument("--epsilon-decay", type=float, default=0.995, help="Epsilon decay per episode")
    parser.add_argument("--buffer-size", type=int, default=50000, help="Replay buffer capacity")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--target-update", type=int, default=200, help="Target net update frequency (train steps)")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Directory to save models")
    parser.add_argument("--save-freq", type=int, default=20, help="Save checkpoint every N episodes")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
