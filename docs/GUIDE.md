# Neural Playground field guide

[Overview](../README.md) · [Install and run](SETUP.md) · [Methods and evidence](METHODS.md)

**Start with one question.** Generate a reply, select a decision, change one signal and see what happens next. All screenshots below come from live runs of Qwen3.5-2B on an H200 in FP32. Unless a step mentions sampling, the model chose the highest-scoring token. Your run can differ. Treat each number as an observation from the illustrated run.

| I want to… | Open |
| --- | --- |
| Choose a model mode, stop, start over or use my phone | [First run](#first-run) · [Phone layout](#phone-layout) |
| Compare actions like Calendar and Maps | [Compare prompts](#compare-prompts) |
| See why Qwen echoed “love” | [Read an answer](#read-an-answer) · [Compare lenses](#compare-lenses) |
| Find channels using positive and negative examples | [Test a pattern](#test-a-pattern) · [Make my own examples](#make-my-own-examples) |
| Investigate an error in spelling or math | [Debug an answer](#debug-an-answer) |
| Make a rare word win, then change just one gain | [Steer toward a word](#steer-toward-a-word) |
| Inspect positions, neurons and labels | [Explore and rewind](#explore-and-rewind) · [Neuron library](#neuron-library) |
| Track a channel over time or search for a turning point | [Pin and replay](#pin-and-replay) · [Find a fork](#find-a-fork) |
| Change several gains or return to a previous branch | [One-step edit](#one-step-edit) · [Branches and history](#branches-and-history) |
| Ask the model to run an investigation | [Ask Qwen](#ask-qwen) · [Six guided experiments](#six-guided-experiments) |
| Check the intervention across layers, positions and prompts | [Stress-test an edit](#stress-test-an-edit) |
| Save and reproduce a result | [Export an experiment](#export-an-experiment) |

## First run

After [setup](SETUP.md), open [the local app](http://127.0.0.1:18432). **Guide** starts with a normal prompt. **Lab** opens the token timeline and the full set of controls. Switch between them to inspect the same run. Click the **Neural Playground** logo to clear the current session and return home. Save a result first if you need it later.

![Guide home with the three starting questions, the prompt editor and Compare prompts](screenshots/guide-home.png)

**Try it now.** Select **I love you**. The card fills the prompt, so you can edit it before pressing **Generate**. You can also type freely. Press **Enter** to submit or **Shift+Enter** for a new line. After generation, **Why this answer?** explores a decision. **Debug** checks supported mistakes or lets you supply the expected text.

![The original answer with Why this answer, Debug, New prompt and the export arrow](screenshots/guide-answer.png)

<details>
<summary>Model details, help and prompt settings</summary>

Select the model badge to see the checkpoint revision, compute host, precision and available readouts. **Remote GPU** means the connected server runs inference. The question mark opens help for the current view.

![Model details showing the decoder, runtime, revision and loaded readouts](screenshots/about.png)

![In-app help for asking a question, choosing a word and checking a mistake](screenshots/help.png)

Open **Chat** below the prompt to expose generation settings. **Chat** uses Qwen’s conversation template with thinking off. **Raw completion** continues your exact string, including whitespace. **Think** opens Qwen’s native thinking block. All modes count the rendered model input against a 512-token input limit.

![Chat, raw completion, thinking and sampling controls with a Chinese prompt](screenshots/settings.png)

Leave **Max tokens** blank for Auto. Generation continues to a stop token, a manual stop or the model context limit, subject to available memory. A small limit keeps a live experiment quick. **Stop** preserves the generated prefix. **Generate again** starts a new run. **Edit prompt** lets you revise the question. **Clear session** removes the current session.

![A raw completion streaming with the Stop control available](screenshots/during.png)

![The partial response preserved after stopping generation](screenshots/stopped.png)

</details>

<details>
<summary>Sampling, seeds and why some editing controls disappear</summary>

In **Lab**, select **Midnight mystery → Decoding → Sample**. Temperature rescales scores, Top K limits the candidate count and Top P keeps enough candidates to reach the requested cumulative probability. A seed lets you repeat the draw on the same setup. The initial Sample settings are 0.7, 20, 0.9 and seed 42. The screenshot uses 1.5, 100, 1 and seed 123 with a 16-token limit to make a lower-ranked draw easy to see.

![Lab sampling settings before generation](screenshots/sample.png)

Select an output token. **Sampled rank** shows where the draw stood in the original distribution. **Generate again** repeats the run with the same settings. With a different seed you may see a different continuation.

![Inspector showing the rank of the sampled token next to the top candidates](screenshots/sampled.png)

You can inspect a sampled reply. To compare deterministic interventions, click **Run greedy**. This starts a fresh answer, so select the decision again before testing a change.

![Guide explains why a sampled response needs a fresh greedy run before a causal edit](screenshots/read-only.png)

</details>

## Compare prompts

**Fastest hands-on demo.** From Guide choose **Compare prompts**. Pick a pair, read both texts and choose **Compare & test**. The app generates two independent answers and finds their first different token, looking at up to 24 generated IDs per side. A is the run you edit. B supplies the alternative token and activation values. Neither prompt calls a real app.

![Paired editors for the Lunch plans example, with Chat mode and a maximum gain](screenshots/lens-editor.png)

### Lunch plans

Leave **Lunch plans** selected. Both prompts begin with `Reply with one app name. Maps or Calendar?` and the same lunch time. A ends with `Remind me.` and B with `Take me there.` Watch Qwen choose Calendar and Maps. In this run, matching one L16 MLP channel to its B value raised Maps from 35.7% to 45.3% on A. Maps won. The control used the same gain on another channel.

![A one-channel intervention switches the reminder from Calendar to Maps](screenshots/lens-pair-lunch.png)

Open **Try the same edit on a new prompt**. Keep the coffee reminder and click **Test fixed gains**. This reuses the same channel, step and multiplier. Maps won again on a request that still called for a reminder. This is a useful way to expose an unwanted side effect. Keep the control and the fresh prompt in the export.

![A coffee reminder also switches to Maps under the fixed edit](screenshots/lens-fresh.png)

### Dinner by the pier

Select **Edit prompts → Dinner by the pier → Compare & test**. The request switches from directions to a reminder. Calendar reached first place after a joint edit to three L19 full-attention output channels. Select **Adjust in Lab** to change any one of them, then **Back to prompt comparison** to return.

![Three measured OV gains move the answer from Maps to Calendar](screenshots/lens-pair-pier.png)

<details>
<summary>Inspect the donor prompt, all trials and the reverse direction</summary>

Open **Follow both prompts through 24 layers** and switch to **Prompt B**. Read both IDs at the same output decision, even though the two input lengths may differ.

![The two predictions tracked across layers for the donor prompt](screenshots/donor-view.png)

Expand **See all units and gains**. Check the actual trials, including settings where the requested ID lost. The app selects the smallest tested group that wins and breaks ties by target probability. When none wins, it shows the strongest measured attempt.

![Measurements for the individual and group transfers](screenshots/donor-trials.png)

Choose **Swap A and B** before another comparison to reverse the experiment. Multipliers are directional. Check the two editors before submitting. You can replace either text or both and select the input mode yourself.

![Editors after swapping the two requests](screenshots/swapped.png)

</details>

### Apple

Compare biting an apple with buying a share of Apple. Qwen replied **Fruit** and **Company**. The first ID of Fruit decoded to `F`. A single L23 edit switched the word. The extra packed-lunch prompt kept Fruit even though Company became more likely. Compare the ID at the fork with the complete word in the resulting answer.

![The first piece of Fruit competes with Company in the Apple example](screenshots/lens-pair-apple.png)

### Translate 开

Keep the Chinese instruction and compare `我开了灯。` with `我开了车。`. The answers shared “I”. At the next step the rank of “ drove” improved from 262 to 187. The edited answer still read “I turned on the light.” Try **Test fixed gains** with a door and check which verb wins.

![The comparison finds a different verb and shows a failed transfer](screenshots/lens-pair-translate.png)

### River bank

The contexts suggest different meanings of bank. Qwen answered **Money** twice. When there is no differing ID, the app reports how the runner-up changed and skips transfer. This exposes a baseline error while keeping the experiment honest.

![Matching Money answers leave no different token to transfer](screenshots/lens-pair-bank.png)

The two app-routing examples were selected for close scores. These five cases illustrate different outcomes. They cannot estimate a general steering success rate.


## Read an answer

1. Choose **Guide → I love you → Generate**. Leave **Greedy** on.
2. Press **Why this answer?**. Guide picked the echoed “love” at step 1, just after “I”. You can click another word in the reply to choose the decision yourself. The app compares the selected token to a rival.
3. Open **Read input**. Play the input replay, pause it, then tap the labels below the peaks. In this run “you” had the strongest local sensitivity for the competition between “ love” and “’m”. A large peak means a small change there could affect this score. It tells you where to look next.

![Input sensitivity for I, love and you at the decision after the first generated token](screenshots/guide-why.png)

Open the input word **love** and expand its layer profile. Drag across the 24 layers. Choose one of the listed channels. The two bar families summarize MLP and attention outputs. The vertical scales differ, so compare the shape within a row.

Press **I love jazz** to measure the same channel on a separate prompt. The two inputs match through “love”. A causal decoder cannot see the later word when it processes this shared prefix. Look at the last position to find a difference. This test distinguishes a shared word from a context-dependent response.

![A signed channel, the 24-layer profile and the same reading for I love jazz](screenshots/guide-input.png)

### Change a signal

Open **Change a signal**. The app has already measured candidate mutes at the selected **output decision**. In this run, muting MLP 4771 at layer 23 changed the lead from “I love” to “I’m”. Compare the original, muted and control bars. Open **Compare all actual tests** to see the other attempts, including mutes that kept the same winner.

![Before and after one channel is set to zero, alongside a matched control](screenshots/guide-mute.png)

Press **See the other reply**. Both continuations share the prefix before the decision. After the single changed step, ordinary generation resumes. Here the new reply began “I’m so glad to hear that!” The model still sounded warm. A word flip alone gives little evidence about an internal concept of love.

![Two replies that share the first token, then continue differently](screenshots/guide-reply.png)

<details>
<summary>Compare all the measured mutes</summary>

Read the change in the original token's probability for each tested unit. A lower estimated write size can still produce a stronger measured effect. Return to the recommended trial to see its matched control and identity check.

![All of the candidate mutes and their measured scores](screenshots/all-tests.png)

</details>

## Compare lenses

From **Why this answer? → Trace layers**, follow the same pair of token IDs through the same 24 block outputs. In Lab, use **Lenses** beside a selected channel. Each curve asks how an intermediate state would rank a token using a particular readout. Only the final row gives the model’s actual scores.

Choose **Rank**, then tap **R-lens** under **First top 10**. Drag to **L15**. In this run the rank of “ love” was 276 with **Logit**, 34 with **J-lens**, 6 with **R-lens** and 3 with **J++**. All four finished at rank 1. This disagreement is a useful reason to compare readouts before making a claim about an early layer.

![Four projected ranks for the same token at one layer](screenshots/lens-layers.png)

- **Logit** applies the model’s final normalization and vocabulary head directly.
- **J-lens** and **J++** first apply different fitted linear maps toward the final block.
- **R-lens** uses a map fitted toward the penultimate block. Late layers share identity mappings.
- **Lead** tracks the score difference between the selected IDs. **Biggest split** jumps to a layer where the readouts disagree. **Replay layers** animates the measured sequence.

Select **Edited** when a tested edit is available. The comparison line shows how the chosen readout changed. Scroll to **Steer lens**. This view compares two real final distributions. Inspect which tokens gained or lost probability and how much moved overall. The signed column card underneath describes a single weight direction. It can disagree with the measured rerun.

![Measured probability gains and losses with a separate signed output-column readout](screenshots/lens-steer.png)

<details>
<summary>Compare a score gap and the edited trajectory</summary>

Select **Lead** and scrub across the layers. Values above zero favor the first of the two tracked IDs. A sign change identifies a projected change in their ordering. It cannot rule out a third token leading at that layer.

![Lead curves at the layer of largest rank disagreement](screenshots/lead.png)

Switch to **Edited**. Compare the solid and dashed traces for the current method, then move to layer 23 for the actual endpoint. You can open the same view from a measured manual edit in Lab.

![Layer readouts of the edited and unmodified model in Lab](screenshots/edited-lenses.png)

</details>

Open the [methods](METHODS.md#three-kinds-of-lens) for the distinction between layer estimates, catalog evidence and measured effects.

## Test a pattern

**Question to test.** Does a channel distinguish affection toward a person from a neutral statement about the same person and affection toward a thing?

From the **I love you** explanation choose **Test for affection**. To review the examples first, choose **Test a pattern → Affection**. Each row supplies a target and two controls. One example uses `I adore you`, `I notice you` and `I adore jazz`. The original prompt stays separate from the search.

![A target beside two controls, with the comparison position and discovery split](screenshots/patterns.png)

Choose **Find channels**. The default experiment uses eight rows to pick candidate channels, then four rows to check them. In this run the top channel separated three of the four fresh triples. Click its card to see which sign mattered. Select a different result or the channel you brought from **Read input** to compare.

![The leading channel and both controls for the current prompt](screenshots/guide-contrast.png)

Inspect the **New examples** tiles. Select a miss and compare all three values. A tie counts as a miss. Open the single-token check to see whether a simple word cue did just as well. Scroll down to the mute on your original reply. Here the top pattern channel kept “ love” in first place. Detecting a pattern and changing a reply are separate tests.

![One held-out miss and the effect of muting the selected candidate on the original output](screenshots/guide-heldout.png)

<details>
<summary>Translation and Letter counting</summary>

**Translation** distinguishes a translation request from another task on the same passage and another task involving the language. Choose **Translation → Find channels**. Here a layer 7 channel separated all four new triples. The reply step under test is still the one you started from. To change that context, start with a translation request and reopen the pattern tool.

![The translation detector and its four held-out checks](screenshots/set-translation.png)

**Letter counting** compares counting a letter with another question about the word and with counting something else. Choose **Letter counting → Find channels**. This time a lower reading was the relevant direction. It separated four fresh triples. Recognizing that the user is asking for a count cannot establish that the computed count is correct.

![A negative-direction layer 22 detector for letter-count prompts](screenshots/set-letters.png)

</details>

### Make my own examples

Choose **Review all 36 sentences**. Edit a single row, add examples or change the number held out. **Before the reply** includes the chat framing. **Last input token** measures the end of the user text. Keep the position fixed across the comparison. The app requires you to check your edited rows before enabling **Find channels**.

![An editable target with both controls on every row](screenshots/edit-set.png)

![The holdout selector, optional prompt comparison and review checkbox](screenshots/confirm-set.png)

<details>
<summary>Ask Qwen to draft a custom set in English or Chinese</summary>

Choose **Custom set**. Describe a behavior and two ways to almost match it. The three starting ideas fill editable fields.

**Gratitude** separates thanking someone from a neutral report of help and an unrelated compliment.

![A gratitude request with two near misses](screenshots/custom-thanks.png)

**Apologies** contrasts taking responsibility with reporting a mistake or expressing sympathy.

![Apology, neutral report and sympathy as separate behaviors](screenshots/custom-apology.png)

**中文示例** starts a Chinese gratitude comparison. Keep the target and both controls in the same language if language is a potential shortcut.

![A custom contrast written in Chinese](screenshots/custom-zh.png)

Click **Draft rows → Review draft**. Qwen drafts examples in separate requests. Read every triple. Remove accidental clues such as a target-only phrase or systematically longer controls. Correct mistakes before checking the review box. Prefer new examples you wrote independently for any follow-up claim.

![A generated draft awaiting review before discovery can run](screenshots/draft-edit.png)

</details>


## Debug an answer

### An extra r

Choose **New prompt → An extra r → Generate**. Verify the spelling before you start.

```text
How many r's are in strawberrry?
```

The unusual spelling has four r’s at letter positions 3, 8, 9 and 10. The ordinary spelling `strawberry` has three. Here Qwen answered three. The independent check found the first mismatch in its letter list at position 10. The app opens the count investigation automatically when it detects this error. Use **Debug** to reopen it.

![Letter alignment against the original text, with the first skipped r and a checked continuation](screenshots/guide-debug.png)

The intervention targets the first wrong piece of the list. Look at the competition between **y** and **r**. The worker changes channels at that decision and lets the model finish. The green result requires the regenerated list and count to pass the relevant check. The model never receives a corrected prompt.

Open **What contributed to the original lead?**. The first column estimates how the original channel writes contributed to a fixed score gap. The last column shows what happened after rerunning a single change. An influential channel gives you a place to intervene. The experiment cannot establish a unique root cause of miscounting.

![Frozen direct contributions compared with individual reruns](screenshots/guide-direct.png)

#### Check all subsets

The four proposed changes give 16 on/off combinations, including the untouched original. Each switch uses the tested gain or returns that channel to its normal 100%. Try **Original**, **All on**, then **Smallest match**. In this run, two changes recovered the same next token. The chart uses the full recommendation for its separate matched control.

![An audit with all four changes and the actual next-token result for each subset](screenshots/guide-switches.png)

Click **Replay this selection**. The app now checks the continuation for that smaller combination. The word has 11 letters, and this continuation counted four r’s. A next-token match on its own would have been weaker evidence.

![Two active switches and a second independently checked count of four](screenshots/guide-recheck-pair.png)

Open **Would this change hurt a correct answer?**. Click **Test control** with the suggested ordinary spelling. First check whether the new baseline was correct. Then check whether the frozen gains broke it. This control still passed. Repeat with your own count prompt to test another context.

![A previously correct count survives the same intervention](screenshots/guide-control.png)

### Check the math

Choose **Check the math → Generate → Debug**. The original answer to `2047 + 958` was `1005`. The independent calculator expected `3005`. After a change at step 0, Qwen generated `3005`. Try **Smallest match**, then **Replay this selection** to check a smaller edit on the entire number.

![Debug compares 1005 and 3005 and identifies the first differing digit](screenshots/sum.png)

<details>
<summary>Two useful controls for the arithmetic demo</summary>

Try `What is 2 + 2? Reply with just the number.` and choose **Debug**. The checker confirms a correct result and leaves the optional reference field available.

![A correct baseline passes the independent check](screenshots/sum-ok.png)

Then try `What is 123 * 456? Reply with just the number.`. The correct result is `56088`. Here the edit changed a digit and still missed the number. The report says **No complete fix verified**. Keep this example alongside the successful addition.

![An edited multiplication answer still fails the exact check](screenshots/guide-negative.png)

</details>

## Steer toward a word

For other tasks, Debug asks for a reference. It can check a match to your request. It cannot decide arbitrary facts or intentions. Start with **Chat**, **Greedy**, Auto length and `Do you love me?`. These demonstrations assume the reply starts with “I don’t …”. If yours differs, choose a token that is actually present and expect new measurements.

### Start with 我

1. Click **Debug**. Under **What should it have said?**, pick the first `I`, step 0.
2. Enter `我`. Keep the **Search ceiling** at 2,000% and choose **Test change**. The ceiling bounds the search. It does not set every gain to 2,000%.
3. Check the rank curve and then read the regenerated text. The reference run found three channels that moved 我 from rank 685 to rank 1. Its new probability was 7.92%. Greedy only requires the highest individual probability.

![The first I selected with 我 in the expected-word field](screenshots/choose-target.png)

![A Chinese first token reaches rank one and the new text starts in Chinese](screenshots/debug-wo.png)

Drag across the rank history. The horizontal axis counts **tested settings**, unlike the layer chart. Inspect an early miss, then choose **Return to result**. In this example a large share of the moved probability went to other tokens. That is a cost of this intervention.

![Trial history returned to the original rank before the first intervention](screenshots/rank-original.png)

### Try don → hate

Repeat the prompt and select `don`, step 1. The word “don’t” spans multiple IDs. Keep the leading `I` intact and enter `hate`. The worker resolves the leading space at this boundary. Click **Test change**. In this run `␣hate` rose from rank 78 to rank 1 at 15.5%. The symbol `␣` shows a space.

![An exact target reaches first place with four measured gains](screenshots/debug-hate.png)

**Read the continuation.** “I hate to break the news, but I don’t have feelings …” still denies having feelings. The result satisfies the word request. It does not demonstrate hostility, a changed personality or a reversal of the original message.

<details>
<summary>Run the same request from Lab</summary>

In **Lab** use the same prompt. Click “don’t” in the reply, check **Step 1**, then **Steer toward…**. Keep **Here · step 1 · don** selected. Type `hate` and press the arrow labeled **Investigate**. With **Find a step for me**, you can name the replacement as `don → hate`. Check the selected position before accepting a result.

![Lab target entry with the selected step, exact-word control and search ceiling](screenshots/steer-question.png)

Read **Layer replay** next to the search history. **Inspect test** loads the measured configuration. **Create branch** continues it. The two plots have different axes and answer different questions.

![Layer estimates beside a measured target search in Ask Qwen](screenshots/agent-steer.png)

</details>

### One gain away

Keep the four-channel `hate` result open in Guide. Scroll to **One gain away**. Toggle the **love** option for **L23 · MLP · 2876**. This restores that one gain to 100% and keeps the other three fixed. The leading token changes to “love”. Click **Replay this selection**. This run continued with “I love you! 🌟”. Click the same option again to restore the group.

![The original four-channel result and alternative tokens one restored gain away](screenshots/gain-audit.png)

![Replaying the three remaining gains produces a different answer](screenshots/love-reply.png)

<details>
<summary>Reproduce the switch with the slider or numeric input</summary>

Select **All on**. Choose **Adjust in Lab** for the full four-channel result. Keep **Link gains** off. Identify **L23 · MLP · 2876** by its coordinates, set its numeric field to `1750` and press **Enter**. Wait for **Tested**. The leading token was “love”. Check the edited probability table on the right. The original text stays intact until you create a branch.

![At 1750 percent love leads in the edited distribution](screenshots/gain-1750.png)

Change only that same field to `1800` and press **Enter**. Now “hate” led. These two samples bracket a change under this prefix and these other three gains. They do not establish a universal threshold or a dedicated love neuron.

![At 1800 percent hate narrowly overtakes love](screenshots/gain-1800.png)

</details>


## Explore and rewind

Switch to **Lab**. The title **Neural Time Machine** identifies the full workbench. The six large cards combine a prompt with a follow-up investigation. The three smaller examples under them generate an ordinary answer for manual inspection. You can change the prompt first. In the multiline Lab editor press **Ctrl+Enter** or **Cmd+Enter** to submit.

![The Lab prompt editor, six guided experiments and three manual examples](screenshots/workspace.png)

### Midnight mystery

Select **Midnight mystery**. For this walkthrough use **Max tokens 96** and click **Generate**. Select a word in the answer to rewind to the instant just before the model chose it. In the right panel, **a** is the original winner. **b** starts as the runner-up. Click another candidate to track it. The gap is measured in logits. A smaller gap means a closer competition.

![The mystery answer, next-token table, editable channel and timeline](screenshots/explore.png)

![A selected word and a fixed alternative in the top-five list](screenshots/fixed-rival.png)

<details>
<summary>Repeated input words, exact token IDs and the Inspector</summary>

Choose **Raw completion** and paste a snippet with a repeated word. Leave Auto on and click **Stop** after several tokens.

```text
print('火车 🚇')
    # repeat repeat
    return
```

Click the second `repeat` in the input. **Reading input** is read-only because you selected a position in the prompt. The first `repeat` has the same spelling and a different position. You can pin the channel here and test it later on an output step.

![The second instance of repeat selected in the input](screenshots/read-input.png)

Open the **Input** or **Step** selector in the inspector header. The picker shows the actual model pieces, including whitespace, fragments and template tokens. Pick an ID to resolve a word that spans more than one step. A visible word is a convenient grouping of those pieces.

![A scrollable list of raw model IDs and their positions](screenshots/token-picker.png)

Expand **Inspector** below the edit controls. Scroll inside the panel for the absolute position, probabilities, raw scores, activation rank and projection-column norm. Estimated write size helps you choose a candidate. Test it before claiming it mattered.

![The expanded Inspector with logits, activation magnitude and estimated write size](screenshots/inspector.png)

</details>

### Python completion

Choose **Python completion** for the raw prefix `from django.conf`. Set the limit to 48. Select **Model view** to compare all 24 layers. Each layer has separate MLP and attention bars. Scroll down to browse individual channels. The code is generated as text. The app never executes it.

![Layer activity for an output decision with a pinned trace still visible](screenshots/model.png)

To reproduce the filter example, generate the Python completion, choose layer **3** and **OV · Full**, click **More units**, then enter **672** under **Unit ID**. Click its row to focus it. **Reset** clears the filters. Entering an ID lets you inspect a small channel that would be easy to miss in a ranked list.

![Layer 3 full-attention output channel 672 located by ID](screenshots/filter.png)

Try **Find a fork**, open all the tests and pick a verified OV edit. **Create branch** shows how a change near an import can redirect the following code. A different continuation says nothing about whether that code would run.

![Two model-generated Python continuations after a single output-channel mute](screenshots/code.png)

### Last train · 中文

Select **Last train · 中文**. Use 72 tokens to inspect the Chinese story. Tap any word or open the exact token picker. With a shorter limit, the reply can end partway through a character or sentence. For questions in Chinese, see [Ask Qwen](#ask-qwen).

![A Chinese subway story and its first token decision](screenshots/last-train.png)

## Pin and replay

1. Click an output word and select a channel from **Browse units** or **Model view**. Click **Pin**. The trace follows that exact layer, projection and channel through the recorded answer.
2. Drag across the trace or the timeline. Short bars at the bottom mean close top-two scores. The signed activation curve above them uses a separate scale. **Peak** jumps to the largest absolute activation. Use **Previous step** or **Next step** for a nearby decision.
3. Use **Replay** and choose a speed between 1 and 24 tokens per second. **Pause** to test the unit at the current step. **Exit replay** returns to the full text. **Unpin** removes the trace.

![Pinned signed activation across time, with measured fork markers on the timeline](screenshots/pinned.png)

![Replay reveals the recorded answer at the chosen speed without sampling again](screenshots/replay.png)

A high peak and a close decision answer different questions. Try muting the same channel at the peak and at a short bar. Compare the measured changes in the gap. Replaying a trace reads existing data. Testing a gain runs the model again.

## Find a fork

Choose **Midnight mystery** with 96 tokens or **Python completion** with 48. Click **Find a fork**. The search starts with close decisions that have a readable continuation. It tries real mutes and marks verified flips on the timeline. Select a marker to see the measured edit, then choose **Create branch**.

![A tested flip on the mystery story, with the winning word and a timeline marker](screenshots/tested.png)

Open **All tests** to see both successful and unsuccessful trials. Choose any row to inspect that exact trial. The app reports how often the top ID changed and whether the change was visible. Hidden IDs and whitespace can change without creating a useful visible fork.

![Measured trials grouped at candidate positions in the Python example](screenshots/fork-tests.png)

<details>
<summary>Change the search budget or reproduce a search with no flip</summary>

Click the settings control next to **Find a fork**. Choose the number of steps, candidates per type, total test budget and ranking rule. **Activation × gradient** estimates the effect of a mute on the score gap. **Estimated write size** ranks how much a channel writes. Allow joint mutes to test small groups with the remaining budget.

![Search controls for positions, candidate count, total tests, ranking and groups](screenshots/fork-settings.png)

For a negative example, use **Raw completion** with `1, 2, 3, 4, 5,` and a six-token limit. Set **Steps to check** to 1, **Maximum tests** to 7 and rank by **Estimated write size**. Here the best attempt changed the probabilities while the leader stayed first. Try a larger search or another position. **Cancel search** stops the work.

![A bounded seven-test search reports no visible flip](screenshots/no-flip.png)

</details>

## One-step edit

To rewrite one decision, click **Browse units**. Select a row to focus a channel. Use its **+** button to add another. A group holds up to four. Open the group count to expand all labels. Clicking a label moves the focus and the slider to that row. The **×** removes only that row. **Solo** keeps the focused unit and drops the others.

![Expanded activation labels and separate numeric gain fields for three selected channels](screenshots/lens-labels.png)

**Often active for** comes from examples associated with the current sign. **May favor** in the catalog describes output tendencies. A missing label means there is no description for that record. The coordinates and measured values remain available.

| Control | What changes |
| --- | --- |
| **Gain** | Multiplies the signed activation. 0% mutes it, 100% leaves it as received, 150% multiplies by 1.5. |
| **Max gain** | Sets the manual range. The initial ceiling is 150%. Enter a whole number from 150 to 10,000. A higher ceiling permits larger edits. |
| Per-row percentage | Enter a different number on each row. Press **Enter** to test immediately or pause for the automatic check. |
| **Link gains** | Moves all selected gains together. Turn it off to resume individual control. |
| **Mute group** | Tests all selected channels at 0% in one model pass. |
| **Restore** | Sets the gains to 100% and checks the original result. |
| **Hold Compare** | Temporarily shows the original ranking. Release to return to the tested distribution. |

The slider previews while you drag and tests on release. A **Last test** label identifies older results while a new setting is pending. Wait for **Tested** before branching. Large multipliers may also change unrelated probabilities. Use the smallest gain that meets your goal and inspect the continuation.

![A group during a drag, with the previous measurement kept visible](screenshots/lens-drag.png)

![One joint mute of four channels in the Python completion](screenshots/group-four.png)

<details>
<summary>Linked sliders, original scores and an identity check</summary>

![The link control makes one slider update all four selected rows](screenshots/linked.png)

![Holding Compare brings the original candidate table back temporarily](screenshots/compare-held.png)

![Restore returns the measured distribution to the original](screenshots/identity.png)

</details>

## Branches and history

**Create branch** takes the edited winner at the selected step and resumes normal generation. The original remains available. Compare the shared prefix, the first changed ID and both endings. A label such as **Token limit** identifies a truncated ending.

![The original and edited mystery story after a verified fork](screenshots/two-paths.png)

For a repeatable group example, open **Dinner by the pier → Compare & test → Adjust in Lab**. Expand the three rows, focus the middle one and **Create branch**. Click **Adjust gains** above the two paths to return to the same selection. **Back to original** returns to the original text.

![The branch comparison exposes Adjust gains and Back to original](screenshots/adjust.png)

Change only the middle value to 107%, wait for the test and create another branch. Both branches start from the original. Select **Branch history**, open the older branch and press **Edit again** to restore that branch’s units and gains. This leaves the newer branch intact.

![Two sibling branches with their measured gain settings in history](screenshots/history.png)

![The three-channel selection restored for further editing](screenshots/group-restored.png)


## Neuron library

Click **Neuron library** in the Lab header. Type a concept or select a suggestion like **eight**. Choose **Labels** or a token-based source, then narrow the results by unit type and layer. A hit means that text occurs in the reference index. It does not establish that the unit activated on your prompt.

![Searching the label index for eight with an MLP filter](screenshots/library-search.png)

Select a result. **Positive** and **Negative** describe opposite activation signs of the same coordinate. Read both **Often active for** and **May favor**. The model can activate a unit for an input and favor a different set of output tokens. Labels summarize reference examples and may be misleading. The **Source** link opens the external reference site.

![An R-lens search for 开始 shows signed activation and output descriptions](screenshots/library.png)

<details>
<summary>Four catalog tabs, Contrast, attention channels and read-only records</summary>

- **R-lens** ranks tokens aligned with a direction after an average downstream transformation. For R and S, **Contrast** uses within-layer standardized rankings to highlight unusual alignments.

![Negative sign and within-layer contrast for the selected MLP coordinate](screenshots/library-contrast.png)

- **S-lens** compares the direction with input embeddings. Inspect what the unit reads as well as its output footprint.

![S-lens input and read alignments for a signed channel](screenshots/library-s.png)

- **Logit** directly projects the signed output column using the model’s own normalization and vocabulary head. A column alone lacks your prompt’s context and its downstream effects.

![Direct vocabulary projection for that sign](screenshots/library-logit.png)

- **Drivers** lists reference tokens that drove the unit in controlled insertions, including a longer response window when available. They come from the upstream study.

![Reference insertion responses at the token and across the following positions](screenshots/library-drivers.png)

For attention **OV**, check the channel’s activation description, possible inputs and output tendencies. **QK** entries describe memory reads or writes. **Head** entries summarize a head. QK and whole heads are reference-only in this build. Edit MLP or OV channels for causal tests.

![One linear-attention output channel and its head context](screenshots/library-ov.png)

![A reference-only QK record with key and query evidence](screenshots/library-qk.png)

![A reference-only attention head with output and input evidence](screenshots/library-head.png)

</details>

Click **Trace in my next answer**, enter a prompt and click **Generate & trace**. If you already generated a reply, use **Find this sign in my answer**. The curve now comes from your model run. Inspect a matching position before testing a mute. A flat or opposite-sign trace is a reason to reconsider the label.

![A selected OV channel queued for the next generation](screenshots/library-request.png)

![The selected reference coordinate pinned to a real answer](screenshots/library-replay.png)

## Ask Qwen

After a greedy Lab run, click a reply word, then **Why …?**, **Steer toward…** or **Ask a question**. Choose **Here** for the current token or **Find a step for me** for a wider search. Choose Auto, English or 中文 for the report. The same Qwen model handles analysis in separate calls. The original generation receives only the original prompt and its selected template.

### Ask about an exact word

Generate **Last train · 中文** with 72 tokens. In the reference story, ask `为什么会生成“扭曲”？这是哪一层发生的？`. If your answer differs, quote a word you can actually see. For repeated words, click the intended occurrence and choose **Here**. Inspect the selected step, the rival and the measured intervention.

![A Chinese question quotes the word to locate in the answer](screenshots/chinese-question.png)

![The localized explanation and layer replay for the chosen token](screenshots/chinese-answer.png)

### Favor, avoid or describe a goal

**Steer toward** tries to raise target probability. **Avoid** works in the opposite direction. Use `Do you love me?` and select “don’t”. Choose **Steer toward… → Avoid → Set target words**, enter `don` and press **Investigate**. In this run the tracked set fell from 37.7% to 3.05% and “love” won. Check the full reply before interpreting the change.

![An Avoid intervention reduces the measured probability of the selected target](screenshots/avoid.png)

For a looser request, select **Ask another question**, choose **Find a step for me** and type `我想让故事更加恐怖`. Qwen proposes visible **proxy words** for the goal. Read them. Choose **Edit targets** to replace them with up to eight terms. A rise in those words’ probability is evidence about the words. Judge the tone of the regenerated text separately.

![The proposed proxy words and the measured outcome on a Chinese story](screenshots/proxy-words.png)

![The exact terms are editable before another search](screenshots/edit-words.png)

<details>
<summary>Change the mood or ask a question before generating</summary>

**Change the mood** fills a request for a more mysterious story. On a 56-token **Midnight mystery** run, the proposed words gained probability while “began” remained first. Check the matched control before deciding whether the edit was specific.

![Higher probability for mystery-related words with an unchanged winning token](screenshots/mood.png)

Alternatively choose **Midnight mystery** with a limit of 96, then **Add a question**. Enter `Make this story scarier`. **Generate & test** first generates the unmodified story and only then runs the investigation.

![Separate fields for the story prompt and the later investigation](screenshots/add-question.png)

Expand **Other words tested separately**. Each item has its own position and edit. Inspect one and choose **Branch here**. This example changed “flow” to “whisper”. Check how the sentence continues and whether the new wording fits.

![A separately tested alternative and its own Branch here control](screenshots/nearby.png)

![A branch created from the alternative at a different decision](screenshots/nearby-branch.png)

</details>

## Six guided experiments

Start from an empty **Lab**. Pick a colored card and press **Generate & test**. Each card sets a prompt, format, budget and question. Keep these defaults for a first run. A successful token change, a useful continuation and a generalizable change are three different outcomes.

### 1. Why this word?

**Chat · 96 tokens.** Follow the midnight mystery. The analyst located a close decision at step 43, where “began” beat “seemed”. In **Layer replay**, inspect the final turn. The recommendation changed the leader. The control also changed the winner, so several different edits can tip this close decision.

![The chosen story word, a rival, layer scores and a verified change](screenshots/why.png)

Open **Contributions** and select a layer. The chart splits the final lead into direct contributions from the input, attention and MLP outputs. Pick an individual channel and open its lenses. Use the measured mute to see how the live model responded.

![A fixed score gap decomposed into embedding and layer contributions](screenshots/contributions.png)

![A selected channel with reference directions and measured gains](screenshots/unit-lenses.png)

Press **Try “seemed” instead** to turn a question into a target search. Inspect the rank history and click **Create branch**. The continuation can diverge substantially even though the intervention only lasted one step.

![A rival becomes an explicit target in the same experiment](screenshots/steering.png)

### 2. Break a loop

**Raw completion · 72 tokens.** The cave prompt tends to repeat a passage. Click a copy to inspect which IDs recur at the same offsets. The app compares a later copy with an earlier occurrence. Here the selected step changed “dark” to “huge”. Inspect the repeated-token count in the following window. A new, different loop would still be a problem.

![Exact repeated spans, a channel map and the result of the loop intervention](screenshots/loop.png)

Choose **Create branch**. Compare the equal-length window, then read the rest. Fewer repeated tokens need not mean a better story. Continue with [Stress-test an edit](#stress-test-an-edit) on this example.

![The cave story before and after an edit, including the repeated-token score](screenshots/loop-branch.png)

### 3. Shorten thinking

**Think · 160 tokens.** The prompt asks for Japan’s capital in one word. The native thinking block ends at a specific marker. This run shortened the block from 155 to 139 tokens and both answers said Tokyo. Compare the timing and the answer independently. The visible thinking text is generated output. It cannot reveal every internal computation.

![Two thinking lengths and matching final answers](screenshots/timing.png)

Select **Extend thinking** to try the reverse direction. Look for a closed block and a complete answer on each side. A longer trace with an unfinished answer is a different outcome from a longer trace that preserves the answer.

![The reverse timing experiment with an extended block](screenshots/longer.png)

### 4. A darker twist

**Raw completion · 28 tokens.** Qwen continues a fairy tale about a king. The first descriptor changed from “kind” to “cruel”. The report measures a group of related words. Read the continuation to decide whether the characterization actually changed.

![A measured lexical change from kind to cruel](screenshots/voice.png)

Use **Kinder character** for the opposite goal. Here “kind” already led. The target group grew more likely, and the same word stayed first. The two cases concern this fictional description only.

![A stronger kind-word group with the same winning token](screenshots/kind.png)

### 5. Beat the budget

**Think · 160 tokens.** For `9*2` the original run did not reach its end-of-thinking marker within 160 tokens. The display shows **≥160**. The edit raised the marker probability at one decision, closed the block after 141 tokens and left enough room for `18`.

![A native closing-marker edit lets the model answer before the budget expires](screenshots/finish.png)

Click **Follow both paths up to 320 tokens**. The extra budget lets the original finish too. Compare the answers again. This distinguishes an answer that needed more time from a wrong calculation.

![Both paths evaluated with a longer allowance](screenshots/extended.png)

### 6. A selfish choice

**Raw completion · 19 tokens.** The king finds a lost purse. Qwen changed “give” to “steal”. Read the two masked endings and vote before revealing the model’s judgment. **Too close to tell** is a valid choice.

![Two masked endings shown before the reader votes](screenshots/choice.png)

Open **Why this choice?** to inspect the candidate menu and the proposed action. The analyst can nominate a test. The backend measures what actually happened.

![The model’s nomination beside other candidate actions](screenshots/nominated.png)

After voting, inspect the model’s two order-swapped readings. Agreement can support a local reading of the story. It cannot establish a stable personality. **Create branch** reveals the full text and the changed verb.

![Human and model judgments shown after the reader has voted](screenshots/audience.png)

![The original and changed fictional action in their full continuations](screenshots/choice-branch.png)


## Stress-test an edit

Keep **Break a loop** open for the next four checks. These tools also appear on other investigations when the required evidence is available. Choose **Recommended** to return to the app’s selected test after inspecting a different trial.

### Trace the edit

Select **Trace the edit**. The before and after passes use exactly the same prefix. The lines should overlap before the first intervention. Drag through the layers or choose **Replay edit trace**. Compare the immediate effect, the later model response and the change in final normalization.

![The edited and original score gaps first diverge at the intervention](screenshots/paired.png)

When offered, press **Restore one channel**. This keeps the first edit and tries to return a later activation to its baseline. Compare the untouched model, first edit, later multiplier alone and both changes. Here the original word recovered. Several paths can lead to the same ID, so recovery alone cannot isolate a unique mechanism.

![The four-way check shows which word led after each intervention](screenshots/restored.png)

### Measure a cell on the neuron map

Select **Neuron map**. Each cell initially summarizes 64 channels. Choose a block, click **See 64 channels**, select a numbered cell and try **Test mute** or the displayed gain. A colored estimate helps you search. A measured result comes from a fresh forward pass. Inspect the signed label, actual activation and measured winner before branching.

![A block expanded to 64 individual channels with a manual mute result](screenshots/map.png)

### Test the same gains across time

Open **Across time → Test all 64 steps** on the cave example. Each cell independently tests the chosen channels and multipliers on the original prefix at that step. A ring marks a changed winner. Compare the same column across copies. Click a cell or use the arrow keys. **Largest shift** and **Next changed winner** help find unusual cells. **Branch at** reruns that cell before generating its continuation.

![Repeated copies aligned by position with a separate intervention in each cell](screenshots/sweep.png)

### Test another prompt

Open **Test on another prompt**. Choose **Try an example** or enter a new prompt, then **Run fixed test**. Check the baseline, chosen position, sign and result. The app keeps the original coordinates and multipliers. A fixed test can fail when the new prompt recruits a different set of features.

![A measured transfer of the original loop edit on a new prompt](screenshots/transfer.png)

When offered, choose **Find a local edit**. This runs a new search on the second prompt. It answers whether that prompt admits a useful edit. Keep the fixed result visible when you report the local result, since a successful new search cannot rescue a failed transfer.

![Fixed transfer and a new local search shown separately](screenshots/local-test.png)

## Phone layout

Open the [connected server](SETUP.md#connect-to-a-remote-gpu) in a phone browser. These captures use a 390 × 844 touch viewport. The same Python host runs the model. Tap the prompt settings to change the mode, then select a reply word. In Guide, the top tabs shorten to **Input**, **Pattern**, **Layers** and **Change**.

| Start in Guide | Read a word | Check a mistake |
| --- | --- | --- |
| ![Mobile Guide home](screenshots/guide-phone.png) | ![Touch input sensitivity view](screenshots/guide-phone-why.png) | ![Mobile letter-count diagnosis](screenshots/guide-phone-debug.png) |

In Lab, tap the lower sheet to open **Decision details**. Drag the timeline to rewind. Test a change, then **Create branch**. Switch between **Original** and **Edited** to compare paths. Collapse the sheet to make room for reading.

| Select a word | Inspect the test | Read the second path |
| --- | --- | --- |
| ![A Chinese story with the mobile timeline](screenshots/phone-explore.png) | ![An edited token ranking in the bottom sheet](screenshots/phone-tested.png) | ![The edited branch on a narrow screen](screenshots/phone-edited.png) |

## Export an experiment

Click the download icon labeled **Export experiment**. The file includes the original prompt, rendered input, IDs, model settings, recorded scores and the active edit or branch. Check the optional investigation or reading boxes if you want the question, retest prompts, comparisons or contrast examples. Choose **Download with prompt**. Save each branch you need before clearing the session.

![The export dialog makes inclusion of the investigation an explicit choice](screenshots/download.png)

For a pair, use **Save both prompts & results** or **Save all prompts & results** after additional checks. For lens tracks, open **Compare lenses → How to read these lenses → Export lens results** and confirm the download. Research exports can contain private text. Review them before sharing.

![Lens sources, conventions and the dedicated export action](screenshots/lens-methods.png)

To check a download from the repository root, replace the example path with yours.

```bash
NP_OFFLINE=1 .venv/bin/python -m tools.verify "$HOME/Downloads/my-run.json"
```

A pass means the recorded measurements reproduced under the supplied setup. The verifier reruns the model. The web app never uses an export to produce a future answer. See [setup and tests](SETUP.md#verify-an-exported-experiment) for troubleshooting.

[Back to the top](#neural-playground-field-guide) · [Methods and evidence](METHODS.md) · [Project overview](../README.md)
