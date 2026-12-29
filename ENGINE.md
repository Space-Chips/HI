# Engine

Engine is the model in this folder (Cognitive Weave v2; the binary is still called `cw`).
Rust, no attention, no Transformer.

- Each token is a **torsor** (a screw motion {Ω, V}) acting on 16 frames in each of 8 semantic spaces.
- Reading a text **composes** those motions. The composed state has a fixed size, whatever the length.
- Each token moves only 3 spaces. The others apply the identity, so they keep what they hold.
- When errors show a recurring structure, Engine **tries a new space** and keeps it only if the
  bits it saves outweigh the bits it costs.

It is an experiment. It has not been compared with any other design, and at about 15 M
parameters it will not be a knowledgeable assistant.

## Run it

All commands run from the project folder.

```bash
cd /Users/yursennezzari/Documents/HI
```

| Goal | Command |
|---|---|
| Start or resume training | `nohup caffeinate -i ./run.sh >> runs/train.log 2>&1 &` |
| Watch progress, ETA, memory | `./status.sh -w` |
| Stop | `pkill -f run.sh; pkill -f 'cw train'` |
| Lower the memory cap | `CAP_GB=10 ./run.sh` (default 14) |
| Unit tests | `cargo test --release` |

Start only one `run.sh` at a time: two would write the same checkpoint.
Keep the Mac plugged in with the lid open.

## Use it

A checkpoint appears after step 500. While training runs, add `--cpu 1` so the tools
do not compete for GPU memory.

```bash
./target/release/cw gen "Newton's second law states" --cpu 1
```

| Command | What it does |
|---|---|
| `gen "prompt"` | continue a text. `--n 200` for length, `--budget 0.9` to stop at half depth when confident |
| `analogy "A" "B" "C"` | apply the transformation A→B to the state of C |
| `hypo "A" "B"` | compose and transfer two ideas, rank by J = novelty + 2·coherence + 2·verified − 0.2·length |
| `inspect "text"` | which spaces each token moves, layer by layer |
| `ask "question"` | generate an answer with optional memory context |
| `learn file.txt` | add relations from a local text file to the memory |
| `bench` | all spaces / selected spaces / selected + early exit. Compare speed only at equal loss |

`analogy` and `hypo` compose states exactly in the first layer only; deeper layers are approximate.
`verified` checks plain arithmetic only, so a high score does not mean the text is true.

### Generated answers

Use `cw ask "What causes heat?"` to generate an answer from the checkpoint.
The model receives the question and, when available, relevant sentences from
the typed memory. It can answer without a memory match. The decoder discourages
repeated phrases. Generated claims can still be wrong, and the checkpoint was
trained for next-token prediction rather than instruction following.

`cw learn facts.txt` adds local material to the memory. The relation extractor
is heuristic, and retrieved context can contain errors. `gen`, `analogy` and
`hypo` remain exploratory generation commands. Arithmetic checks do not establish
the truth of other claims.

## Change settings

Edit the `cw train` line in `run.sh`. Flags: `--steps 30000 --ctx 256 --lr 0.001 --grow-every 3000
--trial-steps 300 --max-spaces 16 --beta 1`. A higher `--beta` makes growth harder; `--grow-every 0`
turns it off. After changing `--steps`, run status as `STEPS=50000 ./status.sh`.

Model size is in `Cfg::default()` in `src/model.rs`. Changing it needs a new run folder (`--out`).

## If something goes wrong

| Symptom | Fix |
|---|---|
| STOPPED | read the end of `runs/train.log`, then start again; it resumes from the last checkpoint |
| Out of memory | lower `CAP_GB`; the batch halves automatically |
| `gradient diverged` | resume with a lower `--lr` |
| Rebuild the data | delete `data/*.bin`, then run `./target/release/cw data` |

Resuming loses the optimiser's momentum (a short bump in loss), and anything since the last
save (every 500 steps).

## Data

About 148 M training tokens: open-phi textbooks, OpenStax math and physics, CAMEL math and physics,
one fifth of NuminaMath. CAMEL is CC-BY-NC and open-phi states no license: check before any
commercial use.

## Seeing the space (not built yet)

Every cell is already a point and a rotation in 3D, so the state can be drawn directly,
with no dimensionality reduction.

**Views, in order of usefulness**

1. **Motion in a space.** One 3D scene per space, 16 frames each. A slider over tokens moves them,
   with trails. Do "force" and "mass" push the same frames? Does a paragraph on time move another space?
2. **Routing map.** A grid of tokens × spaces showing which spaces each token selects. This is what
   `inspect` prints, as colour. It shows at once whether spaces specialise or all do the same thing.
3. **Map of meanings.** One point per sentence: its whole state, projected to 3D with PCA. Physics,
   algebra and prose should separate if the state carries meaning. Draw A, B and `analogy` results
   as arrows to see whether transformations are parallel.
4. **Growth timeline.** Spaces tried, kept and rejected along the loss curve, from `log.jsonl`.

**How to build it, staying in Rust**

Use [Rerun](https://rerun.io), a Rust library with a ready-made 3D viewer and a timeline.

1. Add `cw trace "text"`: run one token at a time and, after each, take the state of each layer.
   For every cell, position = A·anchor + v (the same formula as the model's readout).
2. Log each space as points (`space/3/cells`), with trails as line strips and token index as the timeline.
3. Colour by space, size by how strongly the token selected it.
4. Add `cw map sentences.txt` for view 3.

This needs no change to the model and no retraining. Build it in a separate target folder
(`CARGO_TARGET_DIR=target-viz`) so the binary used by the running training is left alone.

**Read with care:** each space has its own coordinates, so positions cannot be compared between spaces.
Also compare every picture with an untrained model: structure that shows there too means nothing.
