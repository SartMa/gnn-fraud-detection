# Talk script: Catching Fraudsters Who Try to Look Normal

This is a spoken script for the 26-slide deck (`Catching Fraudsters Who Try to Look Normal.pptx`).
Every number matches the deck. The CARE-GNN part (slides 15–23) is the most detailed.

**How to use it:**
- Read the "Say" parts out loud a few times until you can say them in your own words. Don't
  read them word for word in the talk.
- "Point at" tells you where to look on the slide.
- "If asked" gives short answers for likely questions. There is a bigger list at the end.

**Timing:** about 14 minutes, which leaves time for questions in a 15-minute slot.

| Part | Slides | Time | Suggested speaker |
|---|---|---|---|
| Problem and setup | 1–8 | ~4 min | speaker 1 |
| GCN, GraphSAGE, GATv2 | 9–14 | ~3 min | speaker 2 |
| CARE-GNN | 15–23 | ~5 min | speaker 3 |
| The two analyses and conclusions | 24–26 | ~2 min | speaker 4 |

---

## Part 1: Problem and setup

### Slide 1: Title (15 s)

**Say:**
> Hello everyone. In Milestone 1 we asked one question: can graph neural networks catch
> fraudsters who hide by connecting to honest users? Today we answer it. We trained four GNNs
> on three real fraud graphs, including CARE-GNN, which we built ourselves because no
> library has it. Then we ran two deeper analyses on our largest dataset.

### Slide 2: Datasets (35 s)

**Point at:** the three columns.

**Say:**
> Here are our three datasets. In Elliptic, each node is a Bitcoin transaction, and an edge
> means money moved between two transactions. It's the largest, with about 204 thousand
> nodes. In YelpChi, each node is a review. Two reviews are linked if the same user wrote
> them, or if they're about the same product with the same star rating, or in the same
> month. In Amazon, each node is a user account, linked by the same product, the same rating
> within a week, or similar review text.
>
> The task is the same everywhere: label each node as fraud or genuine. We chose these three
> because they are standard benchmarks with published results, and because they differ in
> useful ways. Elliptic changes over time, YelpChi has weak features, and Amazon has very
> strong features.

### Slide 3: Fraudsters' neighbours look honest (35 s)

**Point at:** the left bars first, then the YelpChi edge types on the right.

**Say:**
> This slide is the heart of our project. For a genuine node, almost all of its neighbours
> are genuine too, 87 to 98 percent. But for a fraud node, most neighbours are *also*
> genuine. On Amazon, only 8.6 percent of a fraudster's neighbours are fraud, so 91 percent
> are honest. That's camouflage: fraudsters hide among honest users. If a model simply
> averages a node's neighbours, the fraudster ends up looking honest.
>
> On the right you can see that not every edge type is camouflaged. On YelpChi, "same user"
> edges are 91 percent fraud, while the two "same product" edge types are only about 18
> percent. Keep this in mind, because CARE-GNN uses exactly this.

### Slide 4: Primary metric, AUPRC (35 s)

**Point at:** the three boxes, then the random-guessing numbers.

**Say:**
> How do we score the models? Accuracy is useless here. About 90 percent of nodes are
> genuine, so a model that always says "not fraud" gets 90 percent and catches nobody. F1
> depends on the threshold you pick: the *same* GraphSAGE model on Amazon goes from 0.661 to
> 0.832 just by moving the threshold. And AUROC looks good too easily: GCN on YelpChi gets
> 0.709 AUROC but only 0.318 AUPRC.
>
> So our main metric is AUPRC. Picture it like this: the model ranks every node from most to
> least suspicious, and an investigator checks the list from the top. AUPRC asks whether the
> top of that list is really fraud. 1 is perfect, and random guessing equals the fraud rate:
> 0.065, 0.145 and 0.095.

**If asked "what is the difference between AUPRC and AUROC?":**
> AUROC asks whether fraud is generally ranked above honest nodes, over the whole list. AUPRC
> asks whether the top of the list is clean. With 90 percent honest nodes, a few false
> alarms at the top barely move AUROC but clearly lower AUPRC.

### Slide 5: How we split the data (30 s)

**Say:**
> For Elliptic we split by time. We train on the past, steps 1 to 29, validate on 30 to 34,
> and test on the future, steps 35 to 49, which is the same test period as the original
> Elliptic paper. A random split would leak information from the future.
>
> YelpChi and Amazon use a random 40/20/40 split, the same as the CARE-GNN paper. The split is
> fixed, and features are scaled using training data only. On Elliptic, after tuning, we
> retrain each model on steps 1 to 34. We call this the refit, and it gives the Elliptic
> numbers we report.

### Slide 6: Training procedure (30 s)

**Point at:** the three boxes, 60 → 15 → 5.

**Say:**
> Every model gets exactly the same treatment, so any difference comes from the
> architecture, not from effort. First we tune: we try 20 random settings per dataset and
> keep the one with the best validation score. Then we rerun that best setting with 5
> different random seeds and report the average and the spread on the test set.
>
> Training stops early when validation stops improving, and the F1 threshold is also chosen
> on validation. The test set is never used to make any choice.

### Slide 7: Four GNNs (35 s)

**Point at:** the four columns, left to right.

**Say:**
> Our four GNNs form a ladder, where each step changes only how the neighbours are used.
> - **GCN** blends the node and its neighbours into one average. Does blind averaging fail?
> - **GraphSAGE** keeps the node's own features separate from the neighbour average. Does
>   protecting the node's own signal help?
> - **GATv2** learns a weight for each neighbour. Can the model learn whom to trust?
> - **CARE-GNN** was built for camouflage: it drops neighbours that look different, per edge
>   type.
>
> GCN, GraphSAGE and CARE-GNN are our three required models. GATv2 is an extra reference
> point.

### Slide 8: The two analyses on Elliptic (30 s)

**Say:**
> Our two analyses run on Elliptic, the largest dataset, using the refit models.
>
> Analysis 1 is **robustness**. We don't retrain anything. We only change what the model
> sees at test time, like a fraudster adapting after the model goes live. We remove edges,
> add fake links from fraudsters to honest transactions, add noise to the features, or make
> fraudsters' features look average.
>
> Analysis 2 is **errors by graph structure**. We group the real fraudsters by who their
> neighbours are. "All licit" means every known neighbour is honest. That's camouflage that
> exists in the real data, not something we created, and it covers 236 fraudsters.

---

## Part 2: GCN, GraphSAGE, GATv2

### Slide 9: GCN (25 s)

**Say:**
> GCN takes a weighted average of the node and all its neighbours, so the node's own
> features are just one input among many. It's the weakest GNN on all three datasets. On
> YelpChi it gets 0.318, not far from random at 0.145, because a fraud review gets averaged
> with about 167 mostly honest neighbours. It also over-smooths as we add layers: on Amazon
> it falls from 0.644 to 0.331 at 8 layers.

### Slide 10: GCN analyses (30 s)

**Point at:** the falling line, then the 0.210 in the table.

**Say:**
> Under attack, GCN is the most fragile. One fake link per fraudster drops it from 0.526 to
> 0.218, and five links bring it down to chance. In the real data it catches only 21 percent
> of the camouflaged fraudsters, the lowest of all models.
>
> Something surprising: if we remove *all* the edges, GCN gets *better*, at 0.663. On
> Elliptic the graph hurts GCN more than it helps. It also shows guilt by association: it
> wrongly flags 5 percent of honest nodes whose neighbours are fraud.

### Slide 11: GraphSAGE (25 s)

**Say:**
> GraphSAGE uses two separate weights, one for the node itself and one for the neighbour
> average, so the node's own signal always survives. It's the best model on all three
> datasets, far above GCN: plus 0.4 on YelpChi. Depth barely hurts it, because the self
> weight works like a shortcut. One caveat: on YelpChi it was still improving at our
> 500-epoch limit, so 0.720 is probably an underestimate.

### Slide 12: GraphSAGE analyses (25 s)

**Say:**
> GraphSAGE has the best balance. Removing edges barely changes it. Fake links do hurt it,
> from 0.692 down to 0.374 at 20 links, but much more slowly than GCN. It's the best under
> feature noise, because averaging over neighbours cancels out random noise. It catches 52
> percent of the camouflaged fraudsters, and it never flags honest nodes just because their
> neighbours are fraud.

### Slide 13: GATv2 (25 s)

**Say:**
> GATv2 learns an attention weight for each neighbour. It's far above GCN, and close to
> GraphSAGE on Elliptic and Amazon. It trails for three reasons:
> - the node has no separate self weight;
> - the weights must add up to one, so the result is still an average;
> - the attention is computed from features that fraudsters can fake.
>
> It's also the most expensive model, over one second per epoch on YelpChi.

### Slide 14: GATv2 analyses (25 s)

**Say:**
> Attention handles *natural* camouflage well. GATv2 catches 68 percent of the camouflaged
> fraudsters, the best of the GNNs, because it can turn down honest neighbours. But it can't
> handle *many fake* links: at 20 links it falls to 0.123. With 20 fake neighbours against 1
> or 2 real ones, even small weights add up.

---

## Part 3: CARE-GNN (the main part)

**Transition:**
> So far, none of these models was designed for camouflage. The next one was.

### Slide 15: CARE-GNN, filter neighbours first, then aggregate (45 s)

**Point at:** the five boxes, then the table underneath.

**Say:**
> CARE-GNN means "camouflage-resistant GNN". It comes from a 2020 paper. It isn't in any
> library, so we implemented it ourselves from the paper and checked it against the authors'
> code.
>
> The idea is simple: **before averaging the neighbours, filter them.** Think about checking
> whether someone is a scammer by asking the people they know. If they've made friends with
> lots of honest people on purpose, asking everyone tells you nothing. So you do three
> things. First, make a rough guess of how scammer-like each person is. Second, only listen
> to the contacts whose guess is close to the person's own. Third, do this separately for
> each kind of contact. Those are steps 2, 3 and 4 on the slide.
>
> The table shows the two tricks it defends against. When a fraudster makes its features
> look normal, CARE-GNN compares nodes by *predicted label* instead of raw features. When a
> fraudster connects to honest users, it drops the dissimilar neighbours, separately for
> each edge type.

### Slide 16: Step 1, compare neighbours by predicted label (35 s)

**Point at:** the worked-example table.

**Say:**
> Step 1. A tiny model gives every node one number, a fraud score. It's trained directly on
> the fraud labels, with its own loss. The distance between two connected nodes is then just
> the difference between their scores.
>
> In the example, the centre is a fraud node with a score of 0.8. Neighbours A and B score
> 0.75 and 0.7, which is close, so they probably have the same label. C and D are negative:
> they look honest, so they're far away.
>
> There are two reasons for this design. It's trained on labels, so it's harder to fool than
> raw features. And it's cheap: one subtraction per edge, even with millions of edges.

### Slide 17: Step 2, keep the most similar neighbours per edge type (25 s)

**Point at:** the kept circles versus the crossed-out ones.

**Say:**
> Step 2. For each node and each edge type, we sort the neighbours by that distance and keep
> only the closest share, called p. Here p is 0.5, so the five most similar neighbours stay
> and the five least similar are dropped. Every edge type has its own p, and so does every
> layer. In our code this runs for all nodes at once on the GPU, with one sort per edge type.

### Slide 18: Step 3, the RL rule chooses how many to keep (35 s)

**Point at:** the four rules on the left, then the three lines on the chart.

**Say:**
> Step 3: how big should p be? The paper calls this reinforcement learning, but it's really
> a simple up-or-down rule.
> - Once per epoch, it measures how far the fraud training nodes are from the neighbours
>   they kept.
> - If that distance didn't go up, p goes up by 0.02, so a few more neighbours are kept.
> - If it went up, p goes down by 0.02.
> - When p has just been bouncing up and down for 10 epochs, it freezes.
>
> The chart shows Amazon. "Similar text" stays at 0.5, "same product" settles at 0.38, and
> "same rating" at 0.32. So different edge types end up with different filters, all within
> about 25 epochs.

**If asked "is that real reinforcement learning?":**
> Only in a very simple sense. It's a two-action bandit: move p up or down. There is no
> neural network in it.

### Slide 19: Step 4, combine the relations (30 s)

**Point at:** the formula, then the three labels under it.

**Say:**
> Step 4 puts it together. The node's new representation is its own embedding, plus, for each
> edge type, the average of the kept neighbours multiplied by p.
>
> Notice that **p does two jobs**: it decides how many neighbours are kept, and how loudly
> that edge type speaks. Remember this, because it's the key to the ablation two slides from
> now.
>
> For training, the loss is the classification loss plus 2 times the scorer's loss. Each
> epoch uses all the fraud nodes plus an equal random set of genuine ones. That's called
> under-sampling.

### Slide 20: CARE-GNN results (40 s)

**Point at:** the three big numbers, then the first two "What we learned" points.

**Say:**
> Here are the results: 0.539 on Elliptic, 0.693 on YelpChi and 0.865 on Amazon.
>
> On **YelpChi**, CARE-GNN is second, more than double GCN, and it has the best AUROC of any
> model, 0.916. YelpChi is where camouflage hurts most: its features are weak and only one
> edge type can be trusted. That's the situation CARE-GNN was built for.
>
> On **Elliptic and Amazon** it's below GraphSAGE and GATv2. The reason is in the formula on
> the previous slide: the node and its neighbours are added together before *one shared*
> weight matrix, so CARE-GNN can't keep "self" apart the way GraphSAGE does. On Amazon the
> node's own features are very strong, and mixing in neighbours waters them down.
>
> It's cheap, about as fast as GCN. And our scores are higher than the paper's. With the
> paper's own preprocessing we land within 5 points of it, so the gap comes from our feature
> scaling, not from a bug.

**If asked "why is YelpChi 'most camouflaged' when Amazon fraudsters have fewer fraud neighbours?":**
> Counting neighbours, Amazon is more camouflaged. But on Amazon the features alone already
> get 0.879, so the camouflage barely matters. On YelpChi the features are weak, so you have
> to use the graph, and only one edge type can be trusted. That's where camouflage hurts
> most.

### Slide 21: What the filter does, the ablation (50 s): the most important CARE slide

**Point at:** the three "all → kept" numbers first, then rows A, B and E in the table.

**Say:**
> Does the filter actually work? At the top: yes, mechanically. For fraud nodes, the share of
> fraud among their neighbours roughly **doubles** after filtering, from 18 to 38 percent on
> YelpChi. But 60 to 90 percent of what it keeps is still honest, so camouflage is reduced,
> not removed.
>
> At the bottom: which part of CARE-GNN gives the accuracy? Remember that p does two jobs. So
> we added two control experiments that the paper doesn't have.
> - **Row A** keeps every neighbour at full weight: 0.577 on YelpChi.
> - **Row B** still keeps every neighbour, but at **half weight**: 0.686. That single change
>   gives plus 0.109.
> - **Full CARE-GNN, row E**, is 0.693. That's only 0.007 more than row B.
>
> So most of the gain comes from **turning the neighbours' volume down**, not from
> **choosing** them. Choosing by fraud score does beat choosing at random (row C to row D,
> plus 0.021), so the filter carries real signal, but it's small. And on Amazon, merging the
> edge types into one graph lifts CARE-GNN to 0.891: less mixing helps when the node's own
> features are strong.

**One-line version, if you are short of time:**
> The filter does its job, but most of CARE-GNN's gain comes from giving neighbours less
> weight, not from picking them.

### Slide 22: Depth sweep (30 s)

**Point at:** the three lines, especially Amazon going down.

**Say:**
> Next, depth. We retrained CARE-GNN changing only the number of layers. Amazon wants one
> layer: 0.868, falling to 0.683 at 8 layers. YelpChi needs two: one layer gives 0.593, and
> it stays flat around 0.685 up to 4 layers. Elliptic is noisy.
>
> Each extra layer mixes in neighbours from further away, until fraud and genuine look
> alike. That's called over-smoothing. Depth also costs time: 8 layers is about 10 times
> slower. So 1 to 3 layers is enough, and 8 is never better.

### Slide 23: The similarity-loss weight λ1 (30 s)

**Point at:** the flat Amazon line, and the one point at λ1 = 0.

**Say:**
> The last knob is λ1, the weight of the scorer's loss. At zero the scorer is never trained,
> so the filter ranks neighbours at random. On Amazon that costs 0.026. But **any** weight
> above zero gives exactly 0.868. With one layer, λ1 only scales the scorer's own gradient,
> and the Adam optimiser cancels out that scaling. YelpChi is flat too. Elliptic goes the
> other way, but its validation score doesn't change, so that's mostly noise from the time
> shift. The lesson: keep the loss on, and don't worry about its exact weight.

---

## Part 4: The two analyses and conclusions

### Slide 24: The two analyses in detail (45 s)

**Point at:** the left table first, the "All licit" column; then the right table, the "+20 links" column.

**Say:**
> Here are the two analyses side by side.
>
> On the left, errors by structure. About 1 in 4 real fraudsters is camouflaged: all its
> known neighbours are honest. GCN catches only 21 percent of those, while GATv2 catches 68.
> CARE-GNN catches 39 percent. Its filter always keeps at least one neighbour, and most
> Elliptic fraudsters have only one, so it has nothing to filter out.
>
> On the right, robustness. With 20 fake links per fraudster, GCN falls to chance, GATv2 to
> 0.123 and GraphSAGE to 0.374. CARE-GNN holds at 0.451, because its filter drops the fake
> honest neighbours. That's exactly what it was designed for. Removing all the edges barely
> matters, and it even helps GCN, because on Elliptic the features already summarise each
> transaction's neighbours.

### Slide 25: What the two analyses say together (40 s)

**Point at:** the chart, then go through the four cards left to right.

**Say:**
> Putting it together, there are four messages.
> - **Edge camouflage is the main weakness of GNN fraud detectors.** It happens naturally,
>   and a handful of fake links creates it.
> - **There's a trade-off.** Leaning on the graph protects you against noisy or fake
>   features, but it exposes you to fake links.
> - **The architecture decides how much it hurts.** GCN collapses. GraphSAGE's self weight
>   slows the damage. Attention only helps against a few links. Only CARE-GNN's filter
>   holds.
> - **Elliptic changes over time.** After a dark market shut down around step 43, every
>   model fails. No architecture fixes that.

### Slide 26: Final results (45 s)

**Point at:** the bar chart, then the three conclusions.

**Say:**
> These are the final results, and we draw three conclusions.
>
> **One:** how a GNN uses its neighbours matters more than whether it uses them. GCN is
> below the no-graph MLP on every dataset, while GraphSAGE is the best on every dataset.
>
> **Two:** CARE-GNN helps where camouflage hurts most. It's second on YelpChi with the best
> AUROC, and it's the most robust GNN to fake links.
>
> **Three:** on Amazon and Elliptic, the features carry most of the signal. The MLP alone
> gets 0.879 on Amazon.
>
> To be honest about the limits: tree models like Random Forest and XGBoost beat every GNN
> in the published benchmarks. Thank you, we're happy to take questions.

---

## Questions you may get (short answers)

**About CARE-GNN**

1. **Why is CARE-GNN below the MLP on Amazon and Elliptic?**
   - It adds the node and its neighbour averages together before one shared weight matrix,
     so neighbours water down the node's own strong features.
   - With less mixing (one merged graph) it reaches 0.891 on Amazon.

2. **Why the best AUROC but only second AUPRC on YelpChi?**
   - It orders the bottom of the list better than GraphSAGE, but puts more honest reviews
     at the very top: 14 in its top 250, against 3 for GraphSAGE.
   - Those are honest reviews surrounded by fraud. The filter keeps their suspicious
     neighbours because the node already looks a bit suspicious.
   - AUROC rewards the good bottom; AUPRC punishes the bad top.

3. **CARE-GNN resists fake links. Why does it miss natural camouflaged fraudsters?**
   - 63 percent of Elliptic fraud test nodes have exactly one neighbour, and the filter
     always keeps at least one. So a real fraudster with one honest neighbour can't drop it.
   - With 20 fake links there's plenty to drop, so the filter works.

4. **Why do the YelpChi layer-1 thresholds stay at 0.5?**
   - The up/down rule mostly reacts to its own last move: raising p adds farther
     neighbours, which raises the distance, so p goes back down.
   - After 10 epochs of bouncing, the paper's stopping rule freezes it at 0.5.
   - Deeper layers do move, because their inputs change faster during training.

5. **Why are your CARE-GNN numbers higher than the paper's?**
   - Mostly feature scaling: we standardise, the paper row-normalises.
   - With the paper's preprocessing and training length we land within 3–5 AUROC points of
     it.

6. **Why is the result exactly 0.868 for every λ1 on Amazon?**
   - With one layer, the scorer's loss only touches the scorer's own weights. λ1 just scales
     that gradient, and Adam cancels the scaling.
   - For each seed, all four values learned the same thresholds.

7. **Did under-sampling matter?**
   - No. Class weights, as our other models use, give the same or slightly better results.

**General**

8. **Why AUPRC and not accuracy or F1?** Accuracy rewards saying "never fraud". F1 depends
   on the threshold. AUPRC focuses on fraud and needs no threshold.

9. **Why did removing all edges help GCN on Elliptic?**
   - 71 of Elliptic's 165 features already summarise each transaction's neighbours.
   - So averaging in the neighbours adds little and blurs the node's own signal.

10. **Is the MLP robust to attacks?**
    - It ignores edges, so fake links don't affect it (it stays at 0.606).
    - But it's the worst under feature noise (0.353, against GraphSAGE's 0.579).

11. **Why Elliptic as the "largest" dataset? YelpChi and Amazon have more edges.**
    - It's the largest by nodes: 204 thousand, against 46 thousand and 12 thousand.

12. **Why three different Elliptic numbers for CARE-GNN (0.539, 0.409, 0.368)?**
    - 0.539 is the refit, trained on steps 1–34.
    - The ablation and sweeps train on steps 1–29 only, because they need the validation
      steps. 0.409 is that setup with 5 seeds, and 0.368 is 3 seeds at the tuned depth.

13. **Why not tree models?** They beat every GNN in the published benchmarks. Our project
    compares GNN designs. On these datasets the features are very strong, and the graph
    mainly helps on YelpChi.

---

## Small things to check in the deck before presenting

- **Slide 25, third card:** "self weight and attention limit it" overstates GATv2. Attention
  holds at 1 link (0.585) but falls to 0.123 at 20 links. Better wording: "self weight slows
  it; attention helps only against a few links; only CARE-GNN's filter holds."
- **Slide 26:** "the most robust to injected camouflage edges" is true among the **GNNs**. The
  MLP isn't affected at all because it ignores edges. Saying "most robust GNN" avoids the
  follow-up question.
- **Slides 24–25 don't show the MLP.** Be ready with its numbers: 0.606 under fake links and
  0.353 under feature noise (question 10).
