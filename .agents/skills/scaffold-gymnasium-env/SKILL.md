---
name: scaffold-gymnasium-env
description: Generates custom Farama Gymnasium environments and wrappers, adhering to the latest API standards (e.g., terminated/truncated).
risk: low
source: local
source_repo: antigravity-user/skills
source_type: custom
date_added: 2026-09-10
license: MIT
license_source: local
---

# **Scaffold Gymnasium Environment**

> A deterministic process for scaffolding modern, strictly-validated Farama Gymnasium environments and wrappers for Reinforcement Learning.

## **Overview**

Generate syntactically correct, RL-ready custom gymnasium.Env classes based on user requirements. The goal is to produce robust environments that strictly adhere to the modern Farama Foundation API, bypassing common legacy gym errors and ensuring immediate compatibility with libraries like Stable-Baselines3.

## **When to Use**

* When tasked with creating a new custom reinforcement learning environment from scratch.  
* When asked to write an ObservationWrapper, ActionWrapper, or RewardWrapper.  
* When migrating a legacy OpenAI gym environment to the modern Farama gymnasium standard.  
* When debugging an environment that fails validation checks.

**When NOT to use:**

* When configuring training loops or algorithms (use train\_sb3\_agent instead).  
* When the user specifically requests a legacy gym environment for older library compatibility (clarify before proceeding).

## **The Core Process**

### **Step 1: Gather Requirements**

If the user prompt does not provide sufficient detail, explicitly ask for:

* The structure of the action\_space (Discrete, Box, MultiDiscrete, etc.).  
* The structure of the observation\_space.  
* The core logic for reward calculation.  
* Intended render modes (e.g., 'human', 'rgb\_array').  
* Any specific metrics to track in the info dictionary.

### **Step 2: Scaffold the Environment Class**

Generate a Python class inheriting from gymnasium.Env.

* **\_\_init\_\_**: Initialize self.action\_space and self.observation\_space. Define self.render\_mode.  
* **step(self, action)**: Implement the transition dynamics. Return exactly 5 values: observation, reward, terminated, truncated, info. Ensure the observation is explicitly cast to a NumPy array matching the space.  
* **reset(self, seed=None, options=None)**: Call super().reset(seed=seed) to properly seed the spaces. Process the options dictionary if provided. Return exactly 2 values: observation, info.  
* **render(self)**: Implement rendering logic based on self.render\_mode.

### **Step 3: Scaffold Wrappers (If requested)**

Generate classes inheriting from the specific wrapper type (ObservationWrapper, ActionWrapper, or RewardWrapper). Ensure the respective overriding method (observation(self, obs), action(self, act), or reward(self, rew)) is correctly implemented.

### **Step 4: Verification via Script**

Before presenting the code to the user, execute the bundled verify\_env.py script on the generated file to validate the environment against Gymnasium's internal check\_env utility. Fix any validation errors dynamically.

## **Red Flags**

* **Returning Python lists:** Attempting to return \[1.0, 2.0\] as an observation instead of np.array(\[1.0, 2.0\], dtype=np.float32).  
* **Legacy done flag:** Returning a single boolean done in the step method instead of splitting it into terminated and truncated.  
* **Missing info in reset:** Returning only the observation in reset instead of the required (observation, info) tuple.  
* **Forgetting super().reset():** Omitting super().reset(seed=seed) in the reset method, which breaks random seed propagation in spaces.  
* **Invalid imports:** Using import gym instead of import gymnasium as gym.

## **Verification**

After generating the environment, ensure:

* \[ \] import gymnasium is used exclusively.  
* \[ \] reset() returns a tuple of length 2: (obs, info).  
* \[ \] step() returns a tuple of length 5: (obs, reward, terminated, truncated, info).  
* \[ \] All returned observations are strictly NumPy arrays with matching shapes and dtypes to self.observation\_space.  
* \[ \] The bundled verify\_env.py script executes successfully without raising exceptions from check\_env.

## **Limitations**

* Use this skill only when the task clearly involves creating or modifying Farama Gymnasium environments.  
* Verify generated code and dependencies before executing test loops.  
* Do not treat examples as a substitute for environment-specific tests or logical verification of the reward function.