from robotenv import RobotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


class RewardLogger(BaseCallback):
    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info.items():
                if k.startswith("r_"):
                    self.logger.record_mean("reward_terms/" + k, v)
        return True

class StdClamp(BaseCallback):
    def _on_rollout_end(self):
        self.model.policy.log_std.data.clamp_(-3.0, -0.3)   
    def _on_step(self):
        return True

def make_env(seed):
    def _init():
        env=RobotEnv()
        env=Monitor(env)
        env.reset(seed=seed)
        return env
        
    return _init

if __name__=="__main__":    
    n_envs = 8
    env = SubprocVecEnv([make_env(i) for i in range(n_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        env,
        n_steps=1024,
        batch_size=2048,
        learning_rate=1e-4,
        gamma=0.99,
        ent_coef=0.0,
        target_kl=0.02,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),log_std_init=-1.0),
        tensorboard_log="./logs",
        device="cpu",
        verbose=1,
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=5_00_000 // n_envs,
        save_path="./checkpoints",
        name_prefix="stand",
        save_vecnormalize=True,
    )

    model.learn(total_timesteps=3_000_000, callback=[checkpoint_cb,RewardLogger(),StdClamp()], progress_bar=True)
    model.save("./runs/model")
    env.save("./runs/model_vecnormal.pkl")
