# Rocket landing with a neural network

The goal: a small neural network that lands a simulated 40 m rocket booster on a pad, trained by trial and error with reinforcement learning and backpropagation written from scratch in numpy.

> I am publishing this project in parts. Still to come: the network and its training, trained networks and measured results, a browser viewer that flies the network live, a recorded landing.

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

## Run it

You need Python 3.

```
pip install -r requirements.txt
python tune_baseline.py
python -m unittest discover tests
```

## Limits

- This is a simplified 2D simulation, not a model of any real rocket.
- Sensors are perfect, with no noise, and the engine never shuts down or restarts.
