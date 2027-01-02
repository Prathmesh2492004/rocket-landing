# Rocket landing with a neural network

A small neural network lands a simulated 40 m rocket booster on a pad. It learned by trial and error, using reinforcement learning and backpropagation written from scratch in numpy.

**[Fly it live in your browser](https://prathmesh2492004.github.io/rocket-landing/)**

![The network landing the rocket after being pushed off course in strong wind](docs/landing.gif)

*Live in the browser, in 11 m/s wind with gusts. The rocket is pushed sideways mid-flight and the network recovers. The panel shows the network's real values at each decision.*

## Try it

Open the [live viewer](https://prathmesh2492004.github.io/rocket-landing/), or download this repository and double-click `viewer/index.html`. There is nothing to install. You can push the rocket, change the wind, move the starting point, and race the network against the hand-written controller.

## Results

Share of 2,000 unseen random starts that landed. Every controller flew the same starts.

| Condition | Network, first version | Network, now | Hand-written, now |
|---|---|---|---|
| Standard wind | 96.7% | 97.0% | 99.9% |
| 1.5x wind, the strongest in training | 86.9% | 96.7% | 99.6% |
| 2x wind, beyond training | 66.5% | 85.5% | 94.5% |
| 2.5x wind, beyond training | 55.4% | 69.7% | 80.2% |
| 3x harder push, beyond training | 80.2% | 81.8% | 84.2% |

- **The hand-written controller lands more often, and more gently.** Typical touchdown in standard wind is 0.4 m/s, against 1.2 m/s for the network. The limit is 2.5 m/s.
- **The network uses about 20% less fuel** on flights that both land.
- **Fixing a weakness:** the first network drifted off the pad in steady wind. Feeling the push of the air, plus training in stronger wind, cut its failures in 1.5x wind from 263 to 66 per 2,000. Those two changes were made together, so their effects are not separated.

Speeds, tilts, confidence ranges and causes of failure are in [results/evaluation.md](results/evaluation.md).

![Training curve](results/training.svg)

## The simulation

`rocket/sim.py` flies many rockets at once in 2D: gravity, a throttle limited to 30 to 100%, an engine that swivels up to 8° to steer, engine lag, fuel burn that makes the rocket lighter, air drag, wind and gusts.

Flights start 300 to 600 m up, falling at 30 to 60 m/s, up to 120 m to either side of the pad and tilted up to 15°. A landing counts only if every limit is met:

| Limit at touchdown | Value |
|---|---|
| Falling speed | 2.5 m/s |
| Sideways speed | 1.5 m/s |
| Tilt | 5° |
| Turn rate | 10°/s |
| Distance from centre | 10 m |
| Fuel | must have some left |

## The hand-written controller

`rocket/baseline.py` gives the network something honest to beat. It follows a speed profile, leans towards the pad and against the wind, and steers to hold that lean. An automatic search (`tune_baseline.py`) tuned its gains in the same conditions the network trains in. It has the same air sensor as the network, and it is also told the rocket's exact mass and engine power.

## How the network learns

The network has 13 inputs, two layers of 64 neurons and 2 outputs: throttle and engine angle. It decides 20 times per simulated second. It is not told the wind speed; it only feels how hard the air pushes on its side.

Training (`train.py`) uses PPO, a standard reinforcement learning algorithm:

1. 1,024 simulated rockets fly at once, with some randomness added to every action.
2. A second network, the critic, predicts how well each flight should go.
3. Actions that turned out better than predicted become more likely. Each update is limited, so one lucky batch cannot wreck the network.
4. Starts begin easy, 30 to 80 m up with no wind, and get harder when more than 80% of recent flights land.

The reward is mostly paid at the end: a bonus for landing, more if it is soft and centred, and a penalty for crashing that shrinks the closer it was. A small guide reward for getting closer and slower speeds up learning.

Why numpy and not PyTorch? The network is small enough to train on a laptop processor in 30 minutes, and writing it by hand keeps every step readable. A test checks the gradients against numerical ones.

## Run it

You need Python 3.

```
pip install -r requirements.txt
python train.py --name wind --minutes 30
python evaluate.py runs/wind/best.npz
python plot_training.py wind
python export_viewer.py runs/wind/best.npz
python tune_baseline.py
python -m unittest discover tests
```

Training is timed by the clock, so a rerun will not give exactly the same network.

`runs/wind/` is the current network and `runs/main/` is the first version. Training, choosing the best checkpoint, tuning and the final evaluation all use different random seeds.

## Does the browser match Python?

The browser has its own copy of the physics. `tests/test_parity.py` flies 120 whole flights in both and compares every step; the largest difference is about 2e-12. `tests/test_page.py` runs the page itself. Both need Node.js.

## Limits

- This is a simplified 2D simulation, not a model of any real rocket.
- Sensors are perfect, with no noise, and the engine never shuts down or restarts.
- The network has no memory: each decision uses only what it senses at that moment.
