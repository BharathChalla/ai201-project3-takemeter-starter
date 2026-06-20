# TakeMeter — Planning Document

## Community

**Chosen community:** NBA fan forums — specifically r/nba (Reddit) and RealGM basketball forums, supplemented by the AnandTech sports board NBA playoff threads and the Marc Stein Substack comment section.

**Why this community fits the task:**  
NBA fan spaces are among the most discourse-active communities on the internet. Every game, trade, and player ranking generates a firehose of text across a wide quality spectrum — from rigorous statistical breakdowns to pure emotional venting. The same player (say, Nikola Jokić) can appear in a meticulously sourced GOAT comparison, a dismissive one-liner, and a jubilant in-game reaction post, often within the same thread. This variety makes the NBA fan community well-suited to a discourse quality classifier: the distinctions between argument types are real, consequential, and recognizable to anyone who participates in that space.

---

## Labels

**Label 1 — `analysis`**  
A post that makes a structured argument backed by statistics, historical comparison, or tactical observation. Evidence is specific and verifiable. The author is reasoning toward a conclusion rather than just stating one.

- Example 1: *"Before the series, I thought both teams were evenly matched but favored Lakers slightly due to crunch-time trust in their stars. The Wolves were poor in close games during the regular season, yet they've executed better in the fourth quarters so far."*
- Example 2: *"Playoff points generated (percentage of team's points over career): Jordan 43.7% LeBron 40.3%"*

**Label 2 — `hot_take`**  
A bold, confident opinion stated without supporting evidence. The claim might be correct, but the post asserts rather than argues. Often involves strong predictions, player dismissals, or hyperbolic framing.

- Example 1: *"This series feels over. Minnesota is simply the better deeper team."*
- Example 2: *"Kevin Garnett is overrated; he belongs in the 30-50 all-time range not the top ten."*

**Label 3 — `reaction`**  
An immediate emotional response to a specific in-game moment or game result. Little or no argument — the post expresses surprise, excitement, frustration, or disbelief in the moment. Context is a specific ongoing event.

- Example 1: *"lmao that inbound STEVE LET THIS END I AM A BUSINESS MAN NOW"*
- Example 2: *"O M Gobert!! What a performance. Jordan Walsh goes top 10 in a 2023 redraft."*

---

## Hard Edge Cases

**Case: Post with one stat that supports a bold claim**  
*"LeBron as per usual has the game's lowest plus-minus at -15."*

This could be analysis (uses a specific stat) or hot_take (the stat is cherry-picked and the framing is accusatory). **Decision rule:** If the evidence is a single stat deployed for rhetorical effect rather than as part of a reasoned argument, label it `hot_take`. A single data point without context or comparison does not constitute structured reasoning. → **hot_take**

**Case: Reactive post that contains tactical language**  
*"This Clippers offense is trash. STOP RUNNING THE CLOCK AND RUN A PLAY."*

This has tactical content (clock management, play calling) but is clearly reactive (all-caps frustration, written in-game). **Decision rule:** If the primary register is emotional and the tactical language is incidental rather than the core argument, label it `reaction`. The caps-lock and command structure signal in-the-moment venting, not deliberate analysis. → **reaction**

**Case: Bold prediction with some structural reasoning**  
*"Lakers will win game 5 convincingly, but JJ isn't savvy enough and depth isn't sufficient for three straight victories. Minnesota takes it in 6."*

This has a structure (game 5 prediction + series prediction + brief reasoning) but the reasoning is thin — "not savvy enough" and "depth isn't sufficient" are asserted rather than evidenced. **Decision rule:** If the argument reads as confident assertion with superficial justification (no stats, no specific comparison), label it `hot_take`. → **hot_take**

---

## Data Collection Plan

**Sources:**
- RealGM Basketball Forums — 2025 NBA Playoffs game threads (Lakers/Wolves, Rockets/Warriors, Nuggets/Clippers series) and the Official GOAT Debate thread and Unpopular Basketball Beliefs thread
- AnandTech Sports Forum — 2022 NBA Finals thread
- Marc Stein Substack — reader comments on the "The People's Choice: Nikola Jokić" article (Oct 2023)

**Collection method:** Manual via WebFetch on public forum pages. Text was extracted from page HTML, posts were reviewed individually, and labels were applied based on the taxonomy above.

**Target distribution:** At least 60 examples per label. Actual distribution:
- `analysis`: 64 examples (31%)
- `hot_take`: 81 examples (40%)
- `reaction`: 59 examples (29%)
- **Total: 204 examples**

**If a label were underrepresented:** Fetch additional pages from the RealGM GOAT debate thread (more analysis), the Unpopular Beliefs thread (more hot_takes), or live game threads during playoff games (more reactions).

---

## Evaluation Metrics

**Primary metric — per-class F1 score:**  
Overall accuracy alone would be misleading because the three classes are not equal in difficulty. `analysis` and `hot_take` share overlapping vocabulary (both discuss players and teams at length); `reaction` is more syntactically distinct (shorter, emotional, event-specific). Per-class F1 will reveal whether the model learns all three distinctions or collapses two of them.

**Secondary metric — confusion matrix:**  
The most informative diagnostic. The key question is whether the model confuses `analysis` ↔ `hot_take` (the hardest pair) more than either confuses with `reaction`.

**Accuracy** is reported for the required baseline comparison but is insufficient on its own. A model that always predicts `hot_take` would achieve 40% accuracy on this dataset — higher than random guessing on a 3-class task — without learning anything meaningful.

---

## Definition of Success

A classifier is **useful** if it could plausibly assist community moderation or discourse-quality tagging at scale. That requires:
- Overall test accuracy ≥ 70%
- No individual class F1 below 0.60
- Fine-tuned model outperforms zero-shot Groq baseline by at least 5 percentage points overall

A result above this threshold would allow the classifier to pre-label new posts for human review with meaningful signal. Below this threshold, the model's errors would be frequent enough that the labels would need heavy correction and the pre-labeling would not save annotator time.

**Hardest expected boundary:** `analysis` vs `hot_take`. A post claiming "LeBron is better than Jordan because of his Finals efficiency stats" could plausibly be labeled either way depending on how much weight the annotator puts on the statistical specificity vs. the conclusion-first framing. The model's confusion between these two classes is the most informative failure mode to examine.

---

## AI Tool Plan

**Label stress-testing:**  
Before annotating, label definitions were tested by providing them to Claude with the instruction: "Generate 5 posts that sit on the boundary between analysis and hot_take." Posts produced included one-stat arguments and tactical conclusions stated without supporting data. These forced refinement of the decision rule: a single stat used rhetorically (without comparison or context) → `hot_take`; a stat embedded in a chain of reasoning → `analysis`.

**Annotation assistance:**  
WebFetch was used to collect posts from public forums. Claude applied labels to all 204 posts based on the taxonomy. Every label was assigned according to the rules in this document — no labels were skipped or deferred. The AI usage section in the README discloses the full annotation workflow including which posts were borderline.

**Failure analysis:**  
After running the notebook, wrong predictions from the fine-tuned model will be pasted into Claude with the prompt: "These posts were misclassified. Identify any common patterns in the errors — similar post length, vocabulary, tone, or label pair that keeps getting confused." Results will be verified by re-reading each example and checking whether the pattern holds.
