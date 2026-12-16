import sys

import numpy as np
from robotenv import RobotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

zip_path, stats_path = sys.argv[1], sys.argv[2]
cmd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1

base = DummyVecEnv([lambda: RobotEnv()])
robot = base.envs[0]
robot.fixed_command = np.array([cmd, 0.0, 0.0], dtype=np.float32)
venv = VecNormalize.load(stats_path, base)
venv.training, venv.norm_reward = False, False
model = PPO.load(zip_path, env=venv, device="cpu")

obs = venv.reset()
q, fh, slip, vx = [], [], [], []
prev_xy = None
for _ in range(500):
    a, _ = model.predict(obs, deterministic=True)
    obs, r, done, info = venv.step(a)
    if done[0]:
        print("fell"); break
    d = robot.data
    pos = np.array([d.geom_xpos[g] for g in robot.foot_ids])
    q.append(d.qpos[7:15].copy())
    fh.append(pos[:, 2] - 0.014)                       # foot sphere radius
    if prev_xy is not None:
        touch = robot._foot_contacts()
        slip.append(np.sum(touch * np.linalg.norm(pos[:, :2] - prev_xy, axis=1)) / 0.02)
    prev_xy = pos[:, :2].copy()
    R = d.xmat[robot.torso_id].reshape(3, 3)
    vx.append((R.T @ d.qvel[:3])[0])

q, fh = np.array(q), np.array(fh)
print(f"forward speed      : {np.mean(vx):.3f} m/s")
print(f"hip travel (p2p)   : {np.ptp(q[:, 0::2], axis=0).round(2)} rad")
print(f"knee travel (p2p)  : {np.ptp(q[:, 1::2], axis=0).round(2)} rad")
print(f"foot clearance p95 : {(np.percentile(fh, 95, axis=0) * 1000).round(1)} mm")
print(f"stance foot slip   : {np.mean(slip):.3f} m/s (0 = planted, higher = scooting)")
