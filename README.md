# Action Delay Lab | Reinforcement Learning Under Latency

A Pong policy won **30 out of 30 games**. With a one-step delay between choosing and executing each action, it lost **all 30** from the same starts.

Action Delay Lab studies how policies adapt to late commands in Atari and MuJoCo. Its central experiment holds the number of delayed steps fixed and changes when they occur. In HalfCheetah, grouping the delays together more than doubled the mean return of a fine-tuned state-only policy.

[Interactive report](docs/explorer.html) · [Per-seed results](docs/seeds.csv) · [Paired differences](docs/paired.csv) · [Training protocol](docs/protocol.md)

![Five schedules with 500 delayed steps each and the corresponding returns for four HalfCheetah policies](docs/timing.png)

## Same delay count, different behavior

Suppose a policy issues commands A, B, C, and D. On a delayed step the simulator reads the previous command. Switching back and forth can repeat one command and skip another.

| Step | 1 | 2 | 3 | 4 |
| --- | :---: | :---: | :---: | :---: |
| Issued | A | B | C | D |
| Read from | Current | Previous | Previous | Current |
| Executed | **A** | **A** | B | D |

For a state-only HalfCheetah policy, an even mix of fully delayed and fully immediate episodes gives an expected return of 2,505.8. Sampling a delay independently at every step with probability 0.5 produced just 1,111.2. One possible explanation was variation in the number of delayed actions per episode.

To control for that, each 1,000-step episode was divided into equal blocks. A random half of the blocks used delayed execution, keeping **exactly 500 delayed steps** in every episode. Each cell below averages 20 starts for each of eight training seeds.

| Block length | Mean switches | Original | State only | Velocity history | Command history |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 495.35 | 993.6 | 1,141.5 | 1,341.2 | **1,531.1** |
| 10 | 49.05 | 1,448.8 | 1,958.8 | 2,177.2 | 2,117.3 |
| 50 | 9.55 | 1,618.8 | 2,218.9 | 2,270.2 | 2,333.9 |
| 100 | 4.80 | 1,705.1 | 2,389.7 | 2,407.5 | 2,402.3 |
| 500 | 1.00 | 1,833.1 | **2,451.6** | 2,507.1 | 2,459.6 |

All four policies scored higher with 500-step blocks than with single-step blocks on every training seed. The advantage of command history over state alone shrank from about 390 points to eight. Hopper can terminate early after a fall, so it only participated in the independent-delay test. At 50% delay probability, its state-only return was 3,159.8.

## From reward shaping to delayed control

The original Atari experiments used tabular SARSA(λ). Penalizing the distance between the ball and paddle lifted the mean Pong score from −14.63 to +1.67. A similar adjustment in Boxing moved the score from 57.5 to 57.0. Getting closer puts both fighters within reach.

Pong became more interesting once the state included recent movement. The final `center` policy needed only 14 rows. Three training runs agreed on 12 of them. Swapping the two disputed actions across 20 fresh starts revealed how much the timing of a stop mattered. In one comparison, changing “move down” to “stay” near the target raised the score from 7.00 to 13.75. The [80-game record](data/pong-actions.csv) contains all four combinations.

A one-command queue then introduced a single step of latency. The first step executes a neutral action, and subsequent steps execute the preceding command. The same intervention also reduced returns for linear policies trained with Augmented Random Search (ARS) in MuJoCo.

| Environment | Validation-selected policy | Immediate | One-step delay |
| --- | --- | ---: | ---: |
| Pong | center | +10.33 | −19.10 |
| Boxing | dense | 57.00 | 12.00 |
| HalfCheetah | paired | 3,424.01 | 1,043.94 |
| Hopper | speed | 3,369.95 | 2,662.25 |

These scores use the original environment rewards, three training seeds, and ten matched starts per seed. The expanded experiments below use eight seeds and a different set of 20 starts.

## Does the policy use command history?

Adding the previous command also adds 36 trainable parameters in HalfCheetah. A second history policy uses the previous joint velocities with the same parameter count. Within each seed, all variants start from shared base weights, train for 20 rounds under fixed delay, and use matched validation starts.

| One-step delay | Original | State only | Velocity history | Command history |
| --- | ---: | ---: | ---: | ---: |
| HalfCheetah | 770.1 | **2,281.0** | 2,191.4 | 2,184.2 |
| Hopper | 1,518.0 | **3,293.7** | 3,238.9 | 3,277.0 |

The state-only model achieved the highest mean in both tasks. Yet zeroing the history weights of an already trained command-history policy reduced HalfCheetah return on seven of eight seeds, with a mean loss of 144.6 points. A policy can learn to rely on a signal even when another policy trained without it scores higher.

## Reproduce the report

Download [explorer.html](docs/explorer.html) and open it locally. Compare block lengths **1** and **500** to see how the timing changes. To regenerate the report from the bundled episode statistics and validation records, run the following from the repository root.

```bash
python -m pip install numpy==2.2.6 matplotlib==3.10.6
python report.py
python -m unittest discover -s tests -v
```

Tables, figures, and the standalone page are written to `outputs/`. For training and rollouts, the [experiment protocol](docs/protocol.md) lists simulator dependencies and commands. The repository excludes game files and policy weights.

## Implementation

The project implements policy learning, delayed execution, matched evaluation, and the report on top of Gymnasium, ALE, and MuJoCo. Atari RAM offsets follow the OCAtari implementations for [Pong](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/pong.py) and [Boxing](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/boxing.py).

| Files | Purpose |
| --- | --- |
| [atari.py](atari.py) · [ars.py](ars.py) | Encode discrete states, shape rewards, and train tabular or linear policies. |
| [run.py](run.py) · [train_extra.py](train_extra.py) | Train and evaluate the four tasks and extend the continuous-control seed set. |
| [expanded.py](expanded.py) · [masking.py](masking.py) | Fine-tune observation variants and mask history after training. |
| [jitter.py](jitter.py) · [blocks.py](blocks.py) | Generate random delays and fixed-count schedules. |
| [verify.py](verify.py) · [analysis.py](analysis.py) | Check validation selection, pair seeds, and repeat comparisons leaving out one seed at a time. |
| [report.py](report.py) · [viewer.html](viewer.html) | Render the figures and self-contained explorer. |

A remaining question goes back to Pong. Which command actually ran just before the paddle missed? The archived game scores cannot resolve individual actions. Answering that would require logging issued and executed commands together.
