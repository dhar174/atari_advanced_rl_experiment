---  
name: train-sb3-agent  
description: Configures and executes a Stable-Baselines3 or sb3-contrib training pipeline, including vectorization, callbacks, and tensorboard logging.  
risk: moderate  
source: local  
source_repo: antigravity-user/skills  
source_type: custom  
date_added: 2026-09-10  
license: MIT  
license_source: local  
---

# **Train Stable-Baselines3 Agent**

> Write robust training and evaluation loops for Reinforcement Learning agents using stable-baselines3 and sb3-contrib.

## **Overview**

Design and execute end-to-end training pipelines for reinforcement learning agents. The goal is to establish robust, reproducible training loops that utilize environment vectorization, appropriate callbacks, and integrated logging, leveraging the modern Stable-Baselines3 library.

## **When to Use**

* When tasked with training a reinforcement learning model on a compatible Gymnasium environment.  
* When configuring evaluation metrics and checkpointing during an RL training run.  
* When deploying advanced algorithms (e.g., MaskablePPO, TQC) from sb3-contrib.

**When NOT to use:**

* When the task is strictly to build the environment itself (use scaffold\_gymnasium\_env instead).  
* When the environment has not yet been validated as Gymnasium API compliant.  
* When working with offline reinforcement learning or multi-agent environments not supported by standard SB3.

## **The Core Process**

### **Step 1: Framework Selection**

* **Standard algorithms (PPO, SAC, A2C, DQN):** Use stable\_baselines3.  
* **Specialized algorithms (MaskablePPO, TQC, QRDQN, RecurrentPPO):** Use sb3\_contrib.  
* Ensure the chosen algorithm supports the environment's action space (e.g., do not use SAC for Discrete action spaces).

### **Step 2: Environment Vectorization**

* Wrap the target gymnasium environment using make\_vec\_env.  
* Use DummyVecEnv for simple or low-compute environments.  
* Use SubprocVecEnv (imported from stable\_baselines3.common.vec\_env) for computationally heavy environments to bypass the GIL.

### **Step 3: Callback Configuration**

Always instantiate the following standard callbacks (imported from stable\_baselines3.common.callbacks):

* CheckpointCallback: Save the model at regular intervals to prevent progress loss.  
* EvalCallback: Evaluate the agent periodically on a separate, deterministic evaluation environment to track true generalization performance. **Note:** If using MaskablePPO, you MUST use MaskableEvalCallback from sb3\_contrib.common.maskable.callbacks instead.

### **Step 4: Model Instantiation and Execution**

* Initialize the model with the specified hyperparameters, linking the vectorized env and a tensorboard log directory (e.g., tensorboard\_log="./logs/run\_id/").  
* Write the model.learn() call passing the configured callbacks.  
* Include a post-training model.save() command, directing the output to a designated ./models/ directory with a descriptive filename.

## **Red Flags**

* **Algorithm/Space Mismatch:** Using an algorithm designed for continuous spaces (like SAC or DDPG) on an environment with a Discrete action space.  
* **Overwriting Logs:** Failing to append a timestamp or unique run ID to the tensorboard log directory, resulting in overwritten metrics.  
* **Evaluation on Training Envs:** Passing the training environment to the EvalCallback instead of a separate, isolated evaluation environment.  
* **Missing Action Masks:** Attempting to use MaskablePPO without wrapping the environment in an ActionMasker or ensuring the environment implements action\_masks().

## **Verification**

After configuring the training pipeline, ensure:

* \[ \] The algorithm used aligns with the environment's action space (e.g., verify via isinstance(env.action\_space, gym.spaces.Box) before applying continuous algorithms).  
* \[ \] Environments are wrapped via make\_vec\_env or explicitly vectorized.  
* \[ \] EvalCallback is configured with a completely separate eval\_env.  
* \[ \] CheckpointCallback is implemented.  
* \[ \] tensorboard\_log paths are defined and uniquely named.  
* \[ \] model.learn() actually includes the callback parameter list.

## **Limitations**

* Use this skill only when the task clearly involves training pipelines with stable-baselines3 or sb3-contrib.  
* Verify commands, generated code, and dependencies before executing test loops.  
* Do not treat examples as a substitute for environment-specific testing or hyperparameter tuning.