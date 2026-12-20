# Variables and tensor shapes

[Project overview](../README.md) · [Tensor contracts](../mini_pi/tensor_contracts.py) · [Policy](../mini_pi/mini_pi_policy.py)

## Read an array from left to right

A shape such as `[B,K,A]` has one row per demonstration in the batch, one time position per control in the chunk and one column per motor. The same letters can take local meanings in scalar mathematics. The tables below distinguish the tensor axes, the geometry task and the physical controller.

| Axis | Meaning | Neural route | Reacher |
|---|---|---:|---:|
| B | Examples in the first-stage training batch | 32 | 32 |
| V | Camera slots | 1 schematic | 1 camera |
| H, W | Image height and width in pixels | 8, 8 | 32, 32 |
| S | State scalars per observation | 2 | 10 |
| P | Prefix capacity without optional memory | 4 + 2 + 1 = 7 | 4 + 10 + 2 = 16 |
| D | Language feature width | 16 | 24 |
| d | Width of one attention head | 4 | 8 |
| K | Predicted physical control rows in a chunk | 1 | 4 |
| A | Real-valued controls per row | 1 | 2 |
| N | Euler steps per sampled chunk | 10 for A/C, 0 for B | 8 |

`MiniPiConfig` provides general defaults. The route model overrides them in [fit_first](../train_neural_course.py). The Reacher model uses [neural.json](../configs/neural.json). The diagnostic batch of six in the monitoring logs is deliberately smaller than a training batch.

## One Reacher example

At observation index 12 of `reacher-8400elbow+` the arm is still in the last frame of the movement skill. The hold skill starts at index 13. A window starting at 12 therefore contains only one supervised control row. Its `time_valid` is `[true, false, false, false]` even though both motors are available. Conflating this mask with `control_valid` would teach the policy to execute the next skill early.

| Name | Shape or unit | Interpretation |
|---|---|---|
| `rgb` | [B,V,H,W,3] | Bytes before the action. Each view becomes four patch embeddings. |
| `state` | [B,S] | Two joint cosines, two sines, target x and y, two angular velocities and two fingertip offsets in the raw observation. Normalize before encoding. |
| `state_low/high`, `action_low/high` | [S] or [A] | Bounds fitted from training channels only. Constant channels receive a nonzero span. |
| `goal` and `subtask` | IDs and masks [B,L] | The goal supplies the requested elbow direction. The skill specifies moving or holding with that direction. |
| `camera_valid`, `state_valid` | [B,V], [B,S] | Whether each measured input can enter the prefix. |
| `time_valid`, `control_valid` | [B,K], [B,A] | Supervised time rows versus physical motor availability. Only their intersection contributes to velocity loss. |
| `goal_cache`, `skill_cache` | One KV pair per layer | The goal conditions the skill predictor. The selected skill conditions the action predictor. |
| `executed_rows` | Control steps | Only the first one or two commands are applied before taking another observation. |
| `radius`, `bearing` | m, rad | Polar coordinates of the observed target used by the separate feedback controller. |
| `angle_error`, `gains` | rad, [2,2] | Per-joint angular displacement and gains on displacement and negative angular velocity. |

The skill vocabulary uses 0 for padding, 1 for BOS and 2 for EOS. Reacher instructions occupy 3–4. Motion skills occupy 5–6 and holding skills occupy 7–8. The route policy is a separate model with a different mapping. Do not pass token IDs directly between these two policies.

## Attention and gradients

`queries` have shape [B,Q,Hq,d]. Here Q counts query positions and Hq counts query heads. Each depth has one shared key head and one shared value head. Once the prefix and suffix are joined, `keys` and `values` have shape [B,L,1,d]. The scale in `scores` is the reciprocal square root of d. `allowed` has shape [B,Q,L] and broadcasts across query heads. A masked row with no visible keys has zero probabilities and zero gradient.

| Query stream | Visible keys | How future information is handled |
|---|---|---|
| Observation prefix | Valid prefix | Bidirectional within the available observation |
| Skill labels | Prefix and shifted skill tokens | Causal after the BOS shift |
| Action code labels | Prefix and shifted action codes | Causal, isolated from flow states |
| Noisy action chunk | Prefix and the full noisy chunk | Bidirectional within that chunk, with no teacher codes |

`Value.data` holds the forward array. `Value.edges` stores parent nodes and functions that map upstream gradients back to them. `Value.grad` accumulates contributions before an update. Broadcasting in the forward pass becomes a sum over those axes in the backward pass. A repeated embedding ID must collect a contribution from each occurrence.

## Three clocks

- `time_seconds` indexes observed simulator time in seconds. Adjacent control frames are 0.02 seconds apart.
- `flow_time` belongs to [0,1] and controls interpolation. With clean data a and Gaussian noise e, the training point is `(1-t)a + t e` and the velocity target is `e - a`. Sampling starts at time 1 and subtracts the predicted velocity divided by N at each step.
- `update_count` is the number of AdamW updates received by one parameter. It determines bias correction for the first and second gradient moments. Late-added expert parameters have their own clocks.

## One generated route

| Variable | Meaning |
|---|---|
| `p`, `b` | Public horizontal gap from each endpoint to its turn, and the length budget |
| `sign` | +1 for UP, −1 for DOWN |
| `h` or `height` | Absolute height in [0.75,1.25] |
| `y` | Signed ordinate, equal to sign times height in physical units |
| `z` or `latent_height` | Unbounded flow target obtained by applying atanh to 4(h−1) after clipping |
| `hslot` | Centered height feature 4(h−1) in B/C and zero in A |
| `score` | Nonnegative selects WITHIN. A negative score selects OVER. |
| `active_rows` | Batch indices whose chains have yet to predict STOP |
| `gap` | Absolute difference between generated height and the height at the budget threshold |
| `training`, `draw`, `seed` | Training initialization, sample index for this question and independent generation seed |
| `calls`, `elapsed_ns` | Velocity evaluations and amortized generation time in nanoseconds |

The nominal length is `2 + 2 sqrt(p² + h²)`. A budget equal to the nominal length permits WITHIN. Otherwise the required sequence is OVER followed by EXIT. The checker separately sums the segments of the actual polyline. Adding a collinear checkpoint can preserve length while violating the branch rule.

In group B, the persisted coordinate and length are integers on a 200-unit grid. Decode them by dividing by 200. In A/C the persisted coordinates already use task units. The optional native `Chain` adapter stores each continuous action divided by 1.25. These conversions occur at different interfaces and must never be applied twice.
