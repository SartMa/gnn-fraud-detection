# Talk script: Catching Fraudsters Who Try to Look Normal

This is a spoken script for the 26-slide deck (`Catching Fraudsters Who Try to Look Normal.pptx`).
Every number matches the deck. The CARE-GNN part (slides 15–23) is the most detailed.

**How to use it:**
- Read the "Say" parts out loud a few times until you can say them in your own words. Don't
  read them word for word in the talk.
- "Point at" tells you where to look on the slide.
- "If asked" gives short answers for likely questions. There is a bigger list at the end.

**Timing:** about 15 minutes. If you need to be shorter, use the one-line version on slide 21
and skip the "If asked" parts.

| Part | Slides | Time | Suggested speaker |
|---|---|---|---|
| Problem and setup | 1–8 | ~4 min | speaker 1 |
| GCN, GraphSAGE, GATv2 | 9–14 | ~3 min | speaker 2 |
| CARE-GNN | 15–23 | ~6 min | speaker 3 |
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

Each script below follows its slide in reading order: top to bottom, left to right. The
*(point at …)* cues tell you where the audience should be looking.

**Transition from GATv2:**
> So far, none of these models was designed for camouflage. The next one was.

### Slide 15: CARE-GNN, filter neighbours first, then aggregate (45 s)

**Say:**
> *(point at the title)* CARE-GNN stands for "camouflage-resistant GNN". Its idea is in
> the title: **filter the neighbours first, then aggregate.** A normal GNN averages all
> the neighbours; CARE-GNN first decides which ones to listen to.
>
> *(point at the five boxes, left to right)* It works in five steps.
> - **Box 1:** the input is a graph with several edge types. The paper calls them
>   relations. YelpChi, for example, has three.
> - **Box 2:** a small classifier gives every node a "fraudness" score, and neighbours are
>   compared using that score.
> - **Box 3:** for each edge type, we keep only the most similar share of neighbours, called
>   p. A reinforcement-learning rule tunes p.
> - **Box 4:** we average the kept neighbours within each edge type, then combine the edge
>   types, weighted by p.
> - **Box 5:** a classifier says fraud or genuine.
>
> Boxes 1 and 5 are the same as in any GNN. The three green boxes are what CARE-GNN adds,
> and the next four slides go through them.
>
> *(point at the table)* The table shows the two tricks it defends against. With **feature
> camouflage**, the fraudster makes its own features look normal; CARE-GNN answers by
> comparing neighbours by **predicted label**, learned from the labels, not by raw features.
> With **relation camouflage**, the fraudster connects to many honest users; CARE-GNN answers
> by **dropping dissimilar neighbours, separately for each edge type, before averaging.**
>
> *(point at the footer)* It comes from Dou et al., CIKM 2020. It isn't in any library, so we
> implemented it from the paper and checked it against the authors' code.

### Slide 16: Step 1, compare neighbours by predicted label (40 s)

**Say:**
> *(point at the first formula)* Step 1: **one score per node, at every layer.** A small
> network, the MLP, turns each node's representation into a single number, s_v, which is its
> fraud score. Each layer has its own scorer.
>
> *(point at the D and S formulas)* To compare two neighbours, we squash both scores into the
> range −1 to +1 with tanh and take the difference. That's the **distance** D. The
> **similarity** S is just 1 minus the distance.
>
> *(point at the loss formula)* The scorer is **trained on the labelled training nodes**,
> with its own loss: a standard fraud-or-not loss, binary cross-entropy. So the score learns
> to predict the label.
>
> *(point at the worked example)* Here's an example with made-up numbers. The centre is a
> fraud node with a score of 0.80. Neighbour A has 0.75, so the distance is 0.05 and the
> similarity 0.95. B has 0.70: distance 0.10, similarity 0.90. C and D are negative, so they
> look honest: their distances are 1.10 and 1.40, and their similarities are negative. The
> green rows, A and B, are the ones the filter would keep.
>
> *(point at the two small boxes)* There are two reasons for this design. First, it's
> trained on labels, so the score tracks fraud versus genuine, not surface features a
> fraudster can fake. Second, it's cheap: with one score per node, comparing a node with all
> its neighbours is one subtraction per edge, even with 7 million edges.

### Slide 17: Step 2, keep the most similar neighbours per relation (30 s)

**Say:**
> *(point at the rule)* Step 2 is the filter. For each node and each edge type, sort the
> neighbours by distance and keep the closest **p times the number of neighbours**, rounded
> up. Rounding up means a node always keeps at least one neighbour. Remember that for the
> Elliptic analysis later.
>
> *(point at the circles)* In this picture p is 0.5. The node has 10 neighbours, so the 5
> most similar, from 0.98 down to 0.80, are kept, and the 5 least similar, from 0.65 down to
> 0.10, are dropped.
>
> *(point at the green box)* The key point is that every edge type has its own p, and every
> layer does too. On YelpChi, at layer 3, CARE-GNN keeps 34 percent of the "same user"
> neighbours but only 28 percent of the "same product, same month" neighbours, on average
> over 5 seeds.
>
> *(point at the implementation note)* In our code this runs for all nodes at once on the
> GPU, with one sort per edge type. YelpChi's largest edge type alone has about 6.8 million
> edges.

### Slide 18: Step 3, RL decides how many neighbours to keep (40 s)

**Say:**
> *(point at the first line)* Step 3 decides how big p should be. It runs once per epoch,
> for every layer and every edge type.
>
> *(point at the four numbered rules, one by one)*
> 1. It measures **G**: the average distance between the fraud training nodes and the
>    neighbours they kept.
> 2. If G **did not go up** since the last epoch, the reward is +1, and p goes **up** by
>    0.02, so a few more neighbours are kept.
> 3. If G **went up**, the reward is −1, and p goes **down** by 0.02.
> 4. When the last 10 rewards add up to 2 or less, either way, p is just bouncing up and
>    down, so it has settled and stops changing.
>
> *(point at the green box)* p starts at 0.5. The paper calls this reinforcement learning,
> but it's really a simple two-choice rule, up or down, not deep RL.
>
> *(point at the chart)* This is Amazon, seed 0, over the first 30 epochs.
> - The purple line, "similar text", wobbles around 0.5 and stops at epoch 11, at **0.50**.
> - The green line, "same product", rises a little, then falls, and stops at epoch 21, at
>   **0.38**.
> - The gold line, "same star rating within a week", falls further and stops at epoch 24, at
>   **0.32**.
>
> So different edge types end up with different filters, all within about 25 epochs.

**If asked "is that real reinforcement learning?":**
> Only in a very simple sense. It's a two-action bandit, up or down. There is no neural
> network in it.

### Slide 19: Step 4, combine the relations, weighted by the RL (40 s)

**Say:**
> *(point at the formula)* Step 4 builds the node's new representation. Inside the brackets
> we add up the node's own embedding, plus, for each edge type, p times the average of its
> kept neighbours. Then we apply one weight matrix W and a ReLU.
>
> *(point at the three boxes, left to right; their colours match the formula)*
> - **Black, h_v:** the node keeps its own embedding.
> - **Green, the mean over kept neighbours:** each edge type is averaged separately.
> - **Purple, p:** the threshold from the RL doubles as that edge type's weight, so no
>   attention weights are needed.
>
> So p does **two jobs**: how many neighbours are kept, and how loudly that edge type speaks.
> Keep this in mind for the ablation in two slides. Also notice that the node and its
> neighbours all go through **one shared W**. That matters for the results on the next slide.
>
> *(point at the training loss)* The training loss has three parts. L_GNN is the normal
> fraud classification loss. λ1 times L_Simi trains the scorer from step 1, with λ1 equal to
> 2. The last term is ordinary weight decay.
>
> *(point at the class-balance box)* For class balance, each epoch uses all the fraud
> training nodes plus the same number of randomly picked genuine nodes. This is called
> under-sampling, and it's what the paper does.

### Slide 20: CARE-GNN, results and hyperparameters (45 s)

**Say:**
> *(point at the three numbers)* These are CARE-GNN's test AUPRC, averaged over 5 seeds:
> **0.539** on Elliptic, **0.693** on YelpChi and **0.865** on Amazon.
>
> *(point at the table)* These are the best settings that tuning found. Dropout 0.2 won on
> all three datasets. YelpChi wanted the biggest model, with 3 layers and 128 dimensions,
> while Amazon was best with just one layer. The last column shows what the RL learned. For
> example, on Amazon it keeps 38 percent of "same product" neighbours, 32 percent of "same
> rating", and 44 percent of "similar text".
>
> *(point at "What we learned", one bullet at a time)*
> - **Second on YelpChi**, where camouflage hurts most, and the **best AUROC of any model**,
>   0.916. YelpChi's features are weak and only one edge type can be trusted, which is
>   exactly the situation CARE-GNN was built for.
> - **Below GraphSAGE and GATv2 on Elliptic and Amazon.** As we saw in step 4, the node and
>   its neighbours are summed **before one shared W**, so it can't keep "self" apart the way
>   GraphSAGE does. When the node's own features are strong, mixing in neighbours waters
>   them down.
> - **On YelpChi, the RL keeps "same user" the highest on average**, and filters the two
>   "same product" edge types the hardest.
>
> *(point at the three small cards)* It's cheap: 40 milliseconds per epoch, about 15
> thousand parameters and 577 megabytes on Elliptic, which is about the same as GCN.
>
> *(point at the caveat)* One caveat: our YelpChi AUROC is much higher than the paper's,
> 91.6 against 75.7. When we use the paper's own preprocessing and training length, we land
> within 5 points of it. So most of the gap comes from how we scale the features, not from a
> bug.

**If asked "why is YelpChi 'where camouflage hurts most' if Amazon fraudsters have fewer fraud neighbours?":**
> Counting neighbours, Amazon is more camouflaged. But on Amazon the features alone already
> get 0.879, so the camouflage barely matters. On YelpChi the features are weak, so you need
> the graph, and only one edge type can be trusted.

### Slide 21: CARE-GNN, what the filter does, the ablation (60 s): the most important CARE slide

**Say:**
> *(point at the three cards at the top)* First, does the filter do its job? These numbers
> show the share of fraud among a fraudster's neighbours, before and after filtering. On
> YelpChi "same product, same month" it goes from 0.177 to 0.379. On "same product, same
> star" it goes from 0.187 to 0.387. On Amazon "same product" it goes from 0.176 to 0.383.
>
> *(point at the green box)* So the filter **roughly doubles** the share of fraud
> neighbours. But 60 to 90 percent of what it keeps is still honest. The camouflage is
> reduced, not removed.
>
> *(point at the table)* Next, which part of CARE-GNN gives the accuracy? Each row changes
> one thing.
> - **A** keeps all neighbours at full weight, so there's no filter.
> - **B** keeps all neighbours but gives them half the weight.
> - **C** keeps a random half.
> - **D** keeps the closest half, with no RL.
> - **E** is the full CARE-GNN.
>
> Rows B and C are our own control experiments. The paper doesn't have them.
>
> *(point at "What the ablation shows", one bullet at a time)*
> - **Most of the gain comes from down-weighting the neighbours, not from picking them.**
>   Going from A to B, the only change is halving the neighbours' weight, and that gives
>   plus 0.109 on YelpChi. Going from B to the full model E adds only 0.007 more.
> - **Picking by predicted label does beat picking at random:** from C to D is plus 0.021
>   on YelpChi. So the filter carries real signal, but it's small.
> - **Separate edge types help on YelpChi but hurt on Amazon.** Look at the "merged graph"
>   row. Merging is worse on YelpChi (0.638) but better on Amazon (0.891), because on Amazon
>   the node's own features carry the signal and less mixing helps.
>
> *(point at the last row)* On Elliptic, splitting the edges by the direction of the money
> helps: 0.476 against 0.409.
>
> *(point at the footnote)* The Elliptic numbers here train on steps 1 to 29, not the refit,
> so they're lower than the headline 0.539.

**One-line version, if you are short of time:**
> The filter does its job, but most of CARE-GNN's gain comes from giving neighbours less
> weight, not from picking them.

### Slide 22: CARE-GNN, shallow is enough (depth sweep) (35 s)

**Say:**
> *(point at the chart)* Here we retrained CARE-GNN changing **only** the number of layers:
> 1, 2, 3, 4 and 8. Each point is the test AUPRC averaged over 3 seeds. The ring marks each
> dataset's best score, and the grey area, 4 and 8 layers, is outside our tuning range.
>
> *(point at the right side, one bullet at a time)*
> - **Amazon wants one layer:** 0.868, falling to 0.683 at 8 layers. That's the green line
>   going down.
> - **YelpChi needs two:** 1 layer gives 0.593, then it's flat around 0.685 up to 4 layers.
>   That's the black line.
> - **Elliptic is noisy:** its best test score is at 1 layer, 0.512, but its best validation
>   score is at 3 layers, 0.908. That's the purple line.
> - **Depth costs time:** going from 1 to 8 layers, an epoch goes from 27 to 272
>   milliseconds on YelpChi, and from 28 to 261 on Amazon.
>
> Why do more layers hurt? Each layer mixes in neighbours from one step further away. After
> many layers every node looks like an average of a big part of the graph, so fraud and
> genuine start to look alike. That's called over-smoothing.
>
> *(point at the green box)* So 1 to 3 layers is enough on every dataset, and 8 layers is
> never better.

### Slide 23: CARE-GNN, does the similarity-loss weight λ1 matter? (35 s)

**Say:**
> *(point at the subtitle)* λ1 is the weight of the scorer's loss from step 1. We tried 0,
> 0.5, 1, 2 and 4. The paper uses 2, which is the grey column. All three charts use the same
> scale.
>
> *(point at the panels, left to right)*
> - **Elliptic** is best with the loss **off**, 0.478, and falls to 0.347 at 4. But its
>   validation score stays flat at about 0.89, so this is mostly noise from Elliptic changing
>   over time.
> - **YelpChi** is flat: between 0.686 and 0.705 for every weight.
> - **Amazon:** switching the loss off costs 0.026, giving 0.842. From 0.5 upwards it's
>   exactly 0.868 every time.
>
> *(point at the green box)* The lesson: keep the loss on for YelpChi and Amazon, but its
> exact weight barely matters. At λ1 = 0 the fraud scorer is never trained, so the filter
> ranks neighbours at random.

**If asked "why exactly 0.868 every time on Amazon?":**
> Amazon's CARE-GNN has one layer, and there the scorer's loss only touches the scorer's own
> weights. λ1 just makes that gradient bigger or smaller, and the Adam optimiser
> automatically cancels out the size. So every λ1 above zero trains the same model.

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
