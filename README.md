# Mini_PI

[中文说明](README.zh-CN.md) · [Course report](report.pdf) · [Variables and tensor shapes](docs/variables.md) · [Data dictionary](data/README.md) · [Results](results/net_summary.csv)

Mini_PI is a small, from-scratch implementation of discrete skill prediction and continuous action generation. It explores a specific question. **If a policy samples a continuous waypoint, does its next discrete decision need to see the sampled height?**

The repository includes two independently trained experiments. The course task generates obstacle-avoidance routes under a budget. The robotics experiment predicts skills and motor commands from a camera frame, the state of a MuJoCo Reacher arm and a short instruction. Both use the same layer implementations with separate weights. The design borrows the two-stage training idea from [π₀.₅](https://www.pi.website/download/pi05.pdf). It uses a small vocabulary, fixed slot types and task-specific heads.

NumPy provides arrays and numerical primitives. The project implements the backward pass, projections, embeddings, activation functions, normalization, multi-query attention, masks, Transformer blocks, action codec, flow sampler and AdamW. Training starts from random initialization. All data, trained weights and per-attempt results are included.

## First run

Use Python 3.12 on macOS or Linux. The offline path requires only NumPy. It does not need a GPU, simulation window, external model or dataset download.

```bash
git clone https://github.com/ziyangyangg/Mini_PI.git
cd Mini_PI
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run_checks.command
```

The launcher runs eight numerical checks followed by 47 regression tests. It writes local diagnostics to `runs/dataflow_all.json` and leaves the committed results intact. For a single check, try `bash mini_pi.sh monitor_network.py --stage attention --output-dir runs`. The other stage names are `data`, `gradients`, `flow`, `training`, `chain`, `scoring` and `robot`.

To explore locally, open [dataflow_inspector.html](dataflow_inspector.html) for paired predictions or [source_guide.html](docs/source_guide.html) for searchable source code. Both pages work offline after cloning. Course reports, simulator labels, the diagnostic console and the results viewer retain Chinese text. Code comments, docstrings and the source guide are in English.

## Reproduce a decision

```bash
for group in A C; do
  bash mini_pi.sh evaluate_neural_course.py --one "$group" --training 17 \
    --p 1.1446 --budget 5.03602977049311 --seed 1123476
done
```

Both runs choose UP at height 0.975651. The actual path length is about 5.007992, below the budget. A inserts an unnecessary checkpoint. C selects WITHIN and stops. Both predict the same acceptable final length. This is why answer accuracy and complete-chain validity are separate metrics.

| Course model | Parameters | Joint successes | Rate |
|---|---:|---:|---:|
| A · continuous height hidden from the budget head | 12,355 | 2,895 / 4,608 | 62.83% |
| B · discrete height and length codes | 9,523 | 4,582 / 4,608 | 99.44% |
| C · sampled height visible to the budget head | 12,355 | 4,570 / 4,608 | 99.18% |

A and C share the same first-stage model and generated first waypoint. The change in access improved joint success by 36.35 percentage points on these questions. B had the highest observed rate and differs in representation, parameter count and computational cost. Each setting used three training seeds, 32 held-out spacing families, three budgets per family and 16 draws per question. The previous numerical baseline used the same split.

## Rebuild the experiments

Run these commands in a separate checkout if you want to preserve the bundled checkpoint files, predictions and timing measurements. The first command prepares shared labels. The neural experiment has its own training and evaluation entry points.

```bash
bash mini_pi.sh run_course.py prepare
bash mini_pi.sh train_neural_course.py
bash mini_pi.sh evaluate_neural_course.py
bash mini_pi.sh evaluate_neural_course.py --score-only
bash mini_pi.sh train_reacher.py
bash mini_pi.sh monitor_network.py
bash mini_pi.sh build_dataflow_view.py
```

`--score-only` checks the saved predictions against their task and weight signatures. To replay the earlier non-neural baseline, run `bash mini_pi.sh run_course.py all`. Use `bash mini_pi.sh route_feedback_demo.py` for the separate latent-state diagnostic. These historical results use filenames without the `net_` prefix.

### Optional native simulation

The original environment is Gymnasium Reacher-v5 with MuJoCo physics. Use a machine with working offscreen RGB rendering. The bundled 96 demonstrations already cover 48 paired resets and 3,072 frames. Recollection is optional and replaces the local episode files.

```bash
python3.12 -m venv .sim
.sim/bin/python -m pip install -r requirements-simulation.txt
# Optional recollection. Retrain the policy afterward if the source data change.
bash mini_pi.sh collect_reacher.py
bash mini_pi.sh train_reacher.py
bash mini_pi.sh evaluate_reacher.py
bash mini_pi.sh check_reacher_feedback.py
```

Start evaluation in a fresh environment as these scripts do. Reusing the collection environment changed the final distance of one replay by about 1.6 mm. With a fresh environment, the sampled trace in each of the four conditions matched the stored trajectory.

The 42,960-parameter post-trained policy achieved 93.55% skill accuracy on 512 held-out windows. Pure flow control succeeded on 0/32 new closed-loop trials at either replanning frequency. A separate controller using terminal-pose supervision, joint geometry and predicted skill direction succeeded on 32/32. Mixing in 10% flow actions also achieved 32/32. The experiment does not establish an improvement from the flow component. See [the paired comparison](results/reacher_compare.json).

## Read the implementation

| Step | Source | What to trace |
|---|---|---|
| 1 | [Data preparation](src/prepare_demonstrations.py) and [episode windows](mini_pi/episode_data.py) | Label provenance, group isolation and validity masks |
| 2 | [Tensor contracts](mini_pi/tensor_contracts.py) and [configuration](mini_pi/mini_pi_config.py) | Batch axes, action width and generation limits |
| 3 | [Autodiff](mini_pi/autodiff.py) and [layers](mini_pi/layers) | Local derivatives, shared weights and attention permissions |
| 4 | [Policy](mini_pi/mini_pi_policy.py) and [backbone](mini_pi/vision_language.py) | Goal and skill prefixes, shifted tokens and cached keys |
| 5 | [Action expert](mini_pi/action_expert.py) and [flow](mini_pi/flow_matching.py) | Velocity targets, interpolation and integration sign |
| 6 | [Objectives](mini_pi/training_objectives.py) and [optimizer](mini_pi/training_loop.py) | Valid loss denominators, trainable parameter sets and restoration |
| 7 | [Neural route sampler](mini_pi/neural_route.py) and [checker](mini_pi/route_checker.py) | Generated history, budget branch, STOP and independent scoring |
| 8 | [Diagnostics](monitor_network.py) and [tests](tests) | Leakage interventions, gradient checks and saved-result audits |

Configuration and experimental predictions live in [configs](configs). Checkpoints are under [weights](weights), raw model output under [outputs](outputs) and scores under [results](results). The [presentation notes](docs/presentation_notes.pdf), [mathematical background](docs/pi05_hybrid_reasoning_math.pdf), [AI use record](ai_usage.md) and [earlier numerical experiment](docs/archive/README.md) accompany the current report. Run `bash mini_pi.sh build_source_guide.py` after editing source files to refresh the offline index.
