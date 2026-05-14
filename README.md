# Invariant Latent Structure for Robust Reinforcement Learning

This repository contains our course project on **Invariant Latent Structure for Robust Reinforcement Learning**.

The project studies whether learning a dynamics-aware latent state representation can improve reinforcement learning robustness when the environment changes. We test this idea in a modified CartPole environment with cyclic friction regimes, expanded force actions, and held-out gravity/mass shifts.

The core pipeline is:

```text
raw observation o_t
        ↓
learned latent state z_t
        ↓
stable latent transition structure D
        ↓
PPO policy π(a_t | z_t)
```

## Project Summary

Reinforcement learning policies are often trained in a fixed environment. However, real environments can change. Dynamics may shift because of friction, gravity, mass, noise, or other physical conditions. A policy may perform well in the training environment but fail under these shifts.

This project combines ideas from:

- causal invariance
- causal representation learning
- world-model-style latent state learning
- Bayesian Invariant Prediction
- Proximal Policy Optimization

We ask:

> Can PPO trained on a learned latent state generalize better than PPO trained directly on raw observations?

Our results suggest yes: the latent-state PPO agent is more robust under held-out physical shifts than PPO trained directly on raw observations.

## Modified CartPole Environment

Standard CartPole has four observations:

```text
x          = cart position
x_dot      = cart velocity
theta      = pole angle
theta_dot  = pole angular velocity
```

So the standard observation is:

```text
[x, x_dot, theta, theta_dot]
```

Standard CartPole has two actions:

```text
push left
push right
```

Internally, these correspond to fixed forces:

```text
-10, +10
```

We modify CartPole in two ways.

## 1. Cyclic Friction Regimes

We add a true simulator friction variable:

```text
mu_t ∈ {3e-4, 5e-4, 7e-4}
```

These correspond to low, medium, and high friction regimes.

The agent observes a surface code:

```text
mu_t = 3e-4  ->  c_t = 0.0
mu_t = 5e-4  ->  c_t = 0.5
mu_t = 7e-4  ->  c_t = 1.0
```

The modified observation becomes:

```text
o_t = [x_t, x_dot_t, theta_t, theta_dot_t, c_t]
```

Important distinction:

```text
mu_t = true friction variable used by the simulator
c_t  = observed surface code given to the agent
```

The surface code itself does not change physics. It tells the agent which friction regime is active. The true friction value `mu_t` changes the transition dynamics.

## 2. Expanded Action Space

We expand the action space from two actions to six scalar force values:

```text
[-5, -10, -15, +5, +10, +15]
```

These correspond to:

```text
-5   = push left weak
-10  = push left normal
-15  = push left strong
+5   = push right weak
+10  = push right normal
+15  = push right strong
```

So the action now controls both:

```text
direction + force magnitude
```

At each step, the PPO policy selects one of these six force actions.

## True Transition Dynamics

Let the normal CartPole physical state be:

```text
X_t = [x_t, x_dot_t, theta_t, theta_dot_t]
```

The selected action gives a scalar force:

```text
F(a_t) ∈ {-5, -10, -15, +5, +10, +15}
```

Friction modifies this force:

```text
F_eff = F(a_t) - C * mu_t * sign(x_dot_t) * |x_dot_t|
```

The simulator then updates the CartPole state using this effective force:

```text
X_{t+1} = T(X_t, F_eff)
```

Equivalently:

```text
X_{t+1} = T(X_t, a_t, mu_t)
```

The next observation is:

```text
o_{t+1} = [x_{t+1}, x_dot_{t+1}, theta_{t+1}, theta_dot_{t+1}, c_{t+1}]
```

## Reward

The reward is the standard CartPole survival reward:

```text
r_t = 1
```

for each timestep the pole remains balanced and the cart remains in bounds.

The episode ends when:

```text
the pole angle is too large,
the cart leaves the allowed range,
or the maximum episode length is reached.
```

The maximum episode length is:

```text
500
```

So:

```text
reward = 500
```

means the policy solved the full episode.

## Method Overview

The method has three stages:

```text
1. Learn latent state z_t
2. Infer stable transition mask D
3. Train PPO on the learned latent state
```

## Stage 1: Latent-State Inference

We train an encoder:

```text
z_t = f_phi(o_t)
```

The encoder maps the raw observation to a latent state:

```text
o_t = [x_t, x_dot_t, theta_t, theta_dot_t, c_t]
        ↓
z_t = [z_1,t, z_2,t, ..., z_d,t]
```

The encoder is trained using a simplified world-model-style objective.

The world-model pretraining stage contains four neural-network components:

```text
1. Encoder
   z_t = f_phi(o_t)

2. Decoder
   o_hat_t = g_psi(z_t)

3. Transition model
   z_hat_{t+1} = h_beta(z_t, a_t)

4. Reward model
   r_hat_t = q_omega(z_t)
```

The training loss is:

```text
L_world =
    reconstruction loss
  + transition prediction loss
  + reward prediction loss
```

More explicitly:

```text
L_world =
    ||o_t - o_hat_t||^2
  + 5 ||z_{t+1} - z_hat_{t+1}||^2
  + 0.02 ||r_t - r_hat_t||^2
```

The true reward `r_t` comes from the Gym environment.

The reward model only predicts the environment reward.

### Why use this world-model objective?

PPO later only receives the current latent state `z_t`.

So we want `z_t` to be useful for control, not merely a compressed version of the observation.

The losses shape the encoder as follows:

```text
reconstruction loss:
    z_t should preserve observation information

transition loss:
    z_t should help predict the next latent state after action a_t

reward loss:
    z_t should preserve reward-relevant information
```

So the learned latent state is intended to be:

```text
dynamics-aware + reward-aware
```

## Stage 2: Bayesian Invariant Prediction-Style Mask Inference

After learning `z_t`, we infer stable transition structure in latent space.

For each future latent coordinate:

```text
z_{k,t+1}
```

we treat it as the target:

```text
Y = z_{k,t+1}
```

The possible parent variables are:

```text
{z_{1,t}, z_{2,t}, ..., z_{d,t}, a_t}
```

For each candidate subset `S`, we fit a predictor for `z_{k,t+1}` and compute a score:

```text
score_k(S) =
    MSE_k(S)
  + lambda * Var_e(MSE_{k,e}(S))
  + eta * |S|
```

Each term has a role:

```text
MSE_k(S):
    prediction error for z_{k,t+1}

Var_e(MSE_{k,e}(S)):
    instability of the error across environments

|S|:
    sparsity penalty
```

The environments used for this step are the three friction regimes:

```text
e = 0: mu = 3e-4
e = 1: mu = 5e-4
e = 2: mu = 7e-4
```

The best subset becomes the estimated parent set for `z_{k,t+1}`.

This gives two masks:

```text
D_{z->z}
D_{a->z}
```

### Transition Mask

`D_{z->z}` is a matrix.

```text
D_{z->z}[k, j] = 1
```

means:

```text
z_{j,t} is selected as a parent of z_{k,t+1}
```

`D_{a->z}` is a vector.

```text
D_{a->z}[k] = 1
```

means:

```text
a_t is selected as a parent of z_{k,t+1}
```

Important:

```text
D does not remove actions from PPO.
PPO still chooses among all six actions.
D describes the learned latent transition structure.
```

## Stage 3: PPO Policy Learning

We compare three PPO agents.

## Agent 1: Original-Action PPO

This is the weakest baseline.

Input:

```text
[x_t, x_dot_t, theta_t, theta_dot_t]
```

Action space:

```text
[-10, +10]
```

Policy:

```text
pi_old(a_t | x_t, x_dot_t, theta_t, theta_dot_t)
```

## Agent 2: Expanded Raw PPO

This agent uses the modified observation and expanded action space.

Input:

```text
o_t = [x_t, x_dot_t, theta_t, theta_dot_t, c_t]
```

Action space:

```text
[-5, -10, -15, +5, +10, +15]
```

Policy:

```text
pi_raw(a_t | o_t)
```

## Agent 3: CSR/BIP Latent PPO

This agent first encodes the observation:

```text
z_t = f_phi(o_t)
```

Then PPO acts on the learned latent state:

```text
pi_latent(a_t | z_t)
```

Action space:

```text
[-5, -10, -15, +5, +10, +15]
```

## PPO Details

PPO has two main neural-network outputs:

```text
actor  = policy network
critic = value network
```

The actor outputs action probabilities.

For the latent PPO agent:

```text
z_t -> actor -> pi(a_t | z_t)
```

For six actions, the actor outputs:

```text
[P(-5), P(-10), P(-15), P(+5), P(+10), P(+15)]
```

The critic outputs an expected future reward:

```text
z_t -> critic -> V(z_t)
```

During training:

```text
PPO samples actions from the actor distribution.
```

During deterministic evaluation:

```text
a_t = argmax_a pi(a | z_t)
```

The Gym environment is the ground-truth simulator. At each timestep:

```text
Gym stores the true state internally.
PPO sends only the chosen action to Gym.
Gym updates the true state and returns o_{t+1}, r_t, done.
```

PPO uses the rewards from Gym to compute returns:

```text
G_t = r_t + gamma r_{t+1} + gamma^2 r_{t+2} + ...
```

The critic estimates:

```text
V(z_t)
```

The advantage is:

```text
A_t = G_t - V(z_t)
```

If:

```text
A_t > 0
```

the chosen action was better than expected, so PPO increases its probability.

If:

```text
A_t < 0
```

the chosen action was worse than expected, so PPO decreases its probability.

The critic is updated by:

```text
(V(z_t) - G_t)^2
```

The actor is updated using PPO's clipped policy objective.

## Training and Evaluation Setup

All methods are trained in the base modified CartPole environment:

```text
gravity  = 9.8
masscart = 1.0
friction = cyclic {3e-4, 5e-4, 7e-4}
```

So all methods see cyclic friction during training.

Then the trained policies are evaluated without retraining on held-out physical shifts:

```text
base:
    gravity = 9.8
    masscart = 1.0

high gravity:
    gravity = 30.0
    masscart = 1.0

heavy cart + high gravity:
    gravity = 30.0
    masscart = 3.5

extreme:
    gravity = 40.0
    masscart = 4.5
```

The BIP environments are the friction regimes.

The robustness test environments are the gravity/mass shifts.

## Results

Mean episode reward:

| Environment | Original-action PPO | Expanded raw PPO | CSR/BIP latent PPO |
|---|---:|---:|---:|
| Base | 500.0 | 500.0 | 500.0 |
| High gravity | 276.7 | 328.0 | **500.0** |
| Heavy cart + high gravity | 64.7 | 194.7 | **360.6** |
| Extreme | 45.1 | 87.3 | **135.8** |

Relative reward normalized by base reward:

| Environment | Original-action PPO | Expanded raw PPO | CSR/BIP latent PPO |
|---|---:|---:|---:|
| Base | 1.000 | 1.000 | 1.000 |
| High gravity | 0.553 | 0.656 | **1.000** |
| Heavy cart + high gravity | 0.129 | 0.389 | **0.721** |
| Extreme | 0.090 | 0.175 | **0.272** |

## Interpretation

All methods solve the base environment.

Under shifted dynamics, the methods separate:

```text
CSR/BIP latent PPO > Expanded raw PPO > Original-action PPO
```

The key fair comparison is:

```text
Expanded raw PPO vs CSR/BIP latent PPO
```

Both have:

```text
six-action space
surface-code observation
same base training environment
```

The difference is:

```text
Expanded raw PPO acts on raw observation o_t.
CSR/BIP latent PPO acts on learned latent state z_t.
```

The latent-state policy is more robust under held-out physical shifts.

## Main Takeaway

A dynamics-aware latent state representation can improve PPO robustness under changes in environment dynamics.

In this project:

```text
encoder learns z_t
BIP-style subset search learns stable transition structure D
PPO learns pi(a_t | z_t)
```

The results suggest that latent representations shaped by transition and reward prediction can generalize better than raw observations under gravity and mass shifts.

## Caveat

This is a simplified CSR-inspired implementation.

We do not reproduce the full model-based CSR method.

In particular:

```text
PPO is still trained model-free in the real environment.
The world model is used to pretrain the encoder.
The learned transition model is not used for imagined rollouts.
The inferred masks provide transition structure, but are not a full causal proof.
```
## Repository Structure

This repository is organized as a single notebook-based project:

```text
.
├── CRL_BIP_Experiments(all).ipynb  
├── README.md                    
├── report/
│   └── final_report.tex         
└── presentation/
    └── slides.pdf             

## How to Run

Install dependencies:

```bash
pip install gymnasium stable-baselines3 torch numpy pandas matplotlib scikit-learn
```


## References

This project is inspired by work on invariant prediction, PPO, world models, Bayesian Invariant Prediction, and causal state representations for reinforcement learning.

Key references:

```text
Peters, Bühlmann, and Meinshausen.
Causal inference by using invariant prediction.
JRSSB, 2016.

Schulman et al.
Proximal Policy Optimization Algorithms.
arXiv, 2017.

Hafner et al.
Dream to Control: Learning Behaviors by Latent Imagination.
ICLR, 2020.

Wu et al.
Bayesian Invariance Modeling of Multi-Environment Data.
arXiv, 2025.

Yang et al.
Towards Generalizable Reinforcement Learning via Causality-Guided Self-Adaptive Representations.
ICLR, 2025.
```
