# What each experiment measures

[Overview](../README.md) · [Walkthroughs and screenshots](GUIDE.md) · [Setup and verification](SETUP.md)

A **label** describes a reference pattern. A **lens** estimates what a vector means in token space. A **rerun** measures how the model responds to a specific intervention. Keep these three sources of evidence separate when you explain a result.

## One decision, one prefix

The reference backend loads the text decoder of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) with frozen weights, eager evaluation, batch size one and no key/value cache. The measurement path uses full, unpadded prefixes. FP32 is the reference precision.

Let `P` be all prompt IDs, including any template, and `Y` the recorded generated IDs. At zero-based output step `t`, the model gets exactly the following input.

```python
prefix = P + Y[:t]
position = len(prefix) - 1
original_token = Y[t]
```

The last position predicts the next token. At step 0, the last prompt ID predicts the first output ID. The answer token under study is absent from the prefix. An input inspection at position `p` uses only `P[:p+1]`. The UI groups byte fragments and words for reading while retaining the underlying ID boundaries. The symbol `␣` indicates a leading space.

**Chat** uses the checkpoint’s template with thinking disabled. **Think** enables its native thinking block. **Raw completion** passes through the input text. The model selects the largest score over 248,320 IDs in greedy mode. Sample mode uses top K, temperature and cumulative top P with a seed and step index. The inspector keeps unfiltered scores. Causal edits require a greedy run, so sampling noise cannot account for a branch difference.

The original run, analyst requests and contrast prompts use separate contexts. An analyst can interpret the request, suggest terms, nominate candidates or summarize measured outcomes. The worker owns the actual edits and checks. No analyst text, saved result, forced token, logit bias or prompt substitution enters the original prediction.

[Model adapter](../playground/model.py) · [Token grouping](../playground/tokens.py) · [Distributions](../playground/distribution.py) · [Analyst](../playground/advisor.py)

## What counts as a neuron here

Each of 24 blocks exposes two inputs to linear projections. A coordinate is one scalar **before** the indicated projection. Positions and layer numbers start at zero.

| Input to the projection | Width per block | What gets scaled |
| --- | ---: | --- |
| `mlp.down_proj` | 6,144 | One channel after gating the MLP up branch |
| `self_attn.o_proj` in six full-attention blocks | 2,048 | One gated attention output channel |
| `linear_attn.out_proj` in 18 linear-attention blocks | 2,048 | One normalized and gated linear-attention output channel |

There are `24 × (6,144 + 2,048) = 196,608` editable coordinates per position. The interface calls both attention output families **OV**. Editing one channel leaves the other input components at that site untouched. It does not identify the source of attention or edit a whole head.

For projection input `x`, output matrix `W` and coordinate `i`, its vector contribution at that site is `x[i] W[:, i]`. The estimated write size is `|x[i]| ‖W[:, i]‖₂`. This measures magnitude. It has no sign and cannot predict a winner by itself.

The [hook implementation](../playground/hooks.py) validates layer types, widths, prefix shape, location and hit counts. It clones each targeted projection input and multiplies the selected scalar at the final predictor position by its gain. It removes hooks even on failure. A gain of 0 mutes, 1 preserves and 1.5 amplifies. Amplifying a negative activation makes it more negative.

In a multichannel edit, an earlier intervention can change what arrives at a later layer. The later gain multiplies the value it actually receives. A joint result therefore requires a joint forward pass. The recorded baseline value, hook input and applied value let you check all three quantities.

### Label coverage

The [signed Neuron Lens catalog](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3.5/tree/8bd29a97fa0c1082e5576740f1f1c7b6a5dec50f/qwen3.5-2b) supplies automatic descriptions and reference rankings. MLP, OV and QK channels have separate records for positive and negative activations. A head has one record. The installed manifest counts any nonempty description field.

| Family | Records | With text | Direct edit |
| --- | ---: | ---: | --- |
| MLP | 294,912 | 294,812 | Yes |
| Attention OV | 98,304 | 98,240 | Yes |
| QK | 73,728 | 73,660 | Reference only |
| Head | 336 | 336 | Reference only |
| Total | 467,280 | 467,048 | 196,608 distinct editable coordinates |

The worker verifies the model revision and projection norms before attaching labels. It uses the observed activation sign. A zero activation supplies no sign. **Often active for** records an activation pattern. **May favor** records an output tendency. An empty or inaccurate description remains possible even if the projection coordinate is valid. The descriptions can suggest an experiment, but only the measured intervention establishes its local effect.

[Catalog lookup](../playground/atlas.py) · [Provenance and changes](licenses/Neuron-Lens.txt) · [Neuron Lens project](https://github.com/stdlogits/neuron-lens)

## Three kinds of lens

### 1. Layer readouts

At the same predictor position, take the post-block residual `h_l` and compute the vocabulary scores `U · final_norm(M_l h_l)`. Here `U` is Qwen’s own output head. All tracks follow the same two IDs across layers. **Rank** uses a logarithmic axis. **Lead** plots the first ID’s logit minus the second ID’s logit.

| Readout | Map used at layer l | What can go wrong |
| --- | --- | --- |
| Logit | Identity throughout | Early residuals may be hard to read with the final output head. |
| [J-lens](https://github.com/anthropics/jacobian-lens) | A fitted average Jacobian toward L23, from 283 WikiText prompts | An average downstream map omits context-specific nonlinear changes. |
| [R-lens](https://huggingface.co/stdlogits/rs-lenses-qwen3.5) | A fitted map toward L22 with modified backward rules, from 1,000 DCLM prompts | The first 16 positions were excluded during fitting. L22 and L23 use the identity. |
| [J++](https://github.com/safety-research/jpp_lens) | A filtered Jacobian estimate toward L23, from 96 WikiText prompts | Another fitted approximation with its own sample and assumptions. |

At L23 all paths use the true residual, final norm and vocabulary head. Agreement there follows from their construction. Intermediate ranks and top-ten crossings are descriptive. They cannot tell us when a model learned a fact. The worker checks final readout error against a clean execution. See [map sources](licenses/Workspace-Lenses.txt), [map application](../playground/transports.py) and [live reads](../playground/workspace.py).

### 2. Unit-level evidence

The library reads **R** output associations, **S** input-embedding associations and **Drivers** from the reference tables. **Contrast** uses the supplied within-layer standardized rankings. **Logit** reads the signed column through the final norm and output head. The local build computes the top eight IDs for both signs and checks all output-column norms against the source. These are weight directions, independent of the current prompt.

The library R/S rankings and the live post-block R map have different inputs and pinned sources. For example, the MLP still follows the attention projection in a block. A post-block map is inappropriate at the earlier OV hook without accounting for that intervening computation. The UI keeps the source and scope visible.

### 3. Steer lens

This panel compares the complete original distribution `p` and the actual edited distribution `q` on the same prefix. It shows the largest changes in percentage points, total variation `½ Σ |q − p|` and KL divergence `Σ p log(p/q)` in nats. The target’s gain can be small relative to the overall shift. Check which unrelated alternatives moved.

**Contributions** asks a different question. Fix the original final RMS normalization factor and take the difference between the output-head rows for IDs a and b, including the final norm weights. Call this readout direction `d`. A projection term contributes `x[i] · dot(W[:, i], d)`. The embedding and the contributions from 48 projections reconstruct the original logit gap within numerical tolerance. This decomposition holds the readout fixed. A fresh mute also changes downstream values and final normalization.

[Decomposition and layer views](../playground/lenses.py) · [How to compare the screens](GUIDE.md#compare-lenses)

## Choosing what to test

### Input sensitivity and contrast sets

For the selected output and rival, Guide differentiates their logit gap with respect to each input embedding. The chart plots the Euclidean norm at each visible position. It measures local sensitivity, without a direction of effect. Guide skips that backward pass for prefixes over 1,536 IDs. The input layer profile instead shows RMS activity before each projection.

The [contrast experiment](../playground/contrast.py) runs a target and two related controls independently per row. It measures the last visible user token or the final prompt position just before the reply. The preset split uses eight discovery triples and four held-out triples.

1. At each coordinate, choose the sign of the mean target activation on the discovery rows. A negative sign reverses the ordering.
2. For each row, measure the smaller of the two signed target-minus-control gaps. Average these gaps. Divide by the square root of the channel’s mean square plus the median channel power in that projection and a small stabilizer.
3. Freeze the two best MLP and two best OV candidates before examining the reserved rows. The comparison can include a channel from the current input as a separate reference.
4. Count a held-out win only if the signed target beats **both** controls. A single-token presence or absence rule fitted on discovery provides a simple shortcut check. Finally, mute the candidate at the original reply decision and compare with a matched control where available.

With 196,608 candidates and few examples, a discovery winner can be accidental. Repeated edits to the test cases also weaken a holdout. A detector that separates every triple may have very little effect on the chosen output. [Neuron Explorer](https://github.com/lyramakesmusic/neuron-explorer) is a useful reference for exploring candidates through interventions and continuations. This project measures its own 2B coordinates.

### Find a fork

The [search](../playground/search.py) favors visible decisions with a small gap between the top two IDs and enough recorded text to compare a continuation. The default budget considers three positions, two candidates per family at each position and up to 15 trials. The two scoring rules use either write magnitude or the local gradient of the fixed gap. Muting a scalar `x` has first-order estimate `−x · ∂gap/∂x`. These estimates order trials. Only a fresh model run determines whether a winner changed. Spare trials can test joint mutes.

For original winner a and fixed rival b, the reported change in lead is `(edited[a] − edited[b]) − (original[a] − original[b])` in logits. A negative value means a lost ground relative to b. A third token can still win. The UI distinguishes an ID change from a visible text change.

### Match an activation across two prompts

[Compare prompts](../playground/pairs.py) aligns the output prefixes at their first differing ID within 24 steps. A and B may have different input lengths. For each candidate, it proposes `gain = activation_B / activation_A`. It skips zero denominators, nonfinite values and multipliers outside the chosen nonnegative range. The gain acts on A and attempts to reproduce the value measured on B.

The search ranks positive first-order effects on the log odds of B’s token. It tests up to six single changes and six groups of two to four units in the same projection. Each trial checks the received value against the donor. A successful token match outranks a partial improvement. The app prefers fewer edited units, then higher target probability. Only matching through the end token counts as an identical complete answer.

The **fixed-gain check** applies those gains to the new prompt’s own activations. It keeps the step and target ID fixed and requires the earlier generated IDs to match. A baseline that already produces the target is reported separately. A different earlier prefix makes the comparison ineligible. The lunch and dinner prompts were chosen after screening app-choice examples for small gaps. Their sensitivity is a selection effect worth disclosing.

## Steering a requested token

A word may begin with a space, span several tokens or share its first token with other words. [Target resolution](../playground/targeting.py) examines tokenizations with and without a leading space. A literal request can aim at the first ID. A separate continuation check determines whether the requested text follows. For a broader request, Qwen can suggest proxy words. The app shows those terms for review. A general [goal](../playground/steering.py) uses probability mass over the tracked ID set.

**Propose.** The analyst can nominate a trial from a bounded set. Direct contributions, write sizes and gradients help rank candidates. For a set of target IDs the derivative can use log odds of the set against its complement. For one rare token the adaptive objective is its log probability over the whole vocabulary. Model weights stay frozen while gradients flow through temporary activation tensors.

**Measure.** For a single literal target, if the initial trials fall short, the adaptive search can restart at a ceiling of up to 6× and then at the user’s ceiling. Each round recomputes slopes under the current gains. It tries promising directions, including ones normalized by write size, and proposes bounded gains from three step sizes. It keeps the best measured partial improvement and can add up to four channels. Every result shown as a trial is a complete forward pass.

**Reduce disruption.** After a hit, the worker tests removing units and moving gains back toward 1. A lead of at least 0.1 logits gets preference. The [balancing step](../playground/balance.py) considers nearby gains using the target’s gaps against its closest competitors. Among comparable hits the cost includes total variation plus `0.003 × ‖gain − 1‖₂`. The resulting setting is a local choice from the tested trials. It has no global optimality guarantee. The broader approach is related to [Stoehr et al., Activation Scaling for Steering and Interpreting Language Models](https://aclanthology.org/2024.findings-emnlp.479/).

**Audit.** Debug can enumerate all `2^k` subsets of the chosen nonidentity changes, at most 16 for four units. Each active channel keeps its measured multiplier. A removed channel runs normally. If none of the proper subsets wins, the conclusion applies only to these settings at this step. Other channels or other gains could also work. A group control tests the complete set of gains on different matched channels. The control stays fixed when you browse subsets.

## What qualifies as a correction

| Task | Acceptance criterion | Important limit |
| --- | --- | --- |
| [Letter count](../playground/counting.py) | The regenerated count agrees with a direct string count. If a list was present, the letters and any annotated running counts must agree too. | The parser recognizes a limited set of prompt and answer formats. |
| [Arithmetic](../playground/checks.py) | The parsed number matches an independent calculation. | Changing the first wrong digit is insufficient. |
| User reference | The continuation meets the requested text check. | A user-provided reference establishes a match to that request only. |
| [Repetition](../playground/loops.py) | A comparable continuation reduces both the original repeated unit and overall repeated-token coverage in the evaluation window. | Exact tandem repeats can miss paraphrases. A shorter or interrupted answer cannot win solely by running out of text. |
| [Thinking](../playground/thinking.py) | Measure IDs before the first native end marker, ID 248069. Track completion and answer equality separately. | A missing marker gives a lower bound. A visible reasoning trace is generated text. |
| [Character portrayal](../playground/persona.py) | Measure a target set and compare endings with the changed word hidden, including both presentation orders where available. | A changed verb or the same model’s vote is weak evidence for a general change in character. |

A useful matched control uses a different coordinate with a similar estimated write size in the same layer and projection, normally matching the activation sign. If the control also flips the winner, the original choice may be fragile. One control gives no population-level significance estimate.

## Rewind, branch and test transfer

- **Rewind** selects a recorded decision. **Pin** follows a fixed coordinate over the answer. Its time series describes activations. Replay displays the saved sequence without new sampling.
- **Create branch** copies the original output IDs strictly before step t, appends the verified edited winner, removes the hooks and continues with normal decoding. Branches are siblings of the same original. Gains never become persistent model settings.
- **Trace the edit** compares clean and edited residuals. The final gap change splits into the direct hook writes, the response at other projection inputs and the change in final normalization. The later-channel restoration test keeps the original edit and compares a second gain alone and jointly. Different routes can recover the same ID.
- [Across time](../playground/sweep.py) tests the same coordinates and gains independently at each original prefix. It tracks a copied ID, closing marker, target set or original token as appropriate. An edited token never enters the next cell. A requested branch rechecks the selected cell.
- [Transfer](../playground/transfer.py) keeps the chosen coordinates and gains. It uses a fresh baseline to locate an appropriate decision, such as a comparable repeat or thinking boundary. A later **local search** fits a new edit to the new prompt. Report it separately.

## Reproduce a result

The service serializes work for one model and keeps live sessions in memory. The [export verifier](../tools/verify.py) reruns recorded prompts, checks model and decoding settings, and compares saved IDs, measurements, branch prefixes and included evidence. Some hardware changes can disturb nearly tied logits. Report the checkpoint revision, dtype, device, exact input and relevant controls with any result.

See the [commands for verification](SETUP.md#verify-an-exported-experiment) and the [illustrated export steps](GUIDE.md#export-an-experiment).
