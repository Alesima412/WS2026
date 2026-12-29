---
layout: seminar
seminar: true
order: 3
title: "SimpleFold: The bitter lesson all over again?"
research_category: Authoring example
hook: Why a plain transformer can fold proteins—and why it still learns from AlphaFold
description: A concise template for a scientific seminar article.
student_author: Alexander Sideridis Mahns
supervisor: Gabriel Macias de Oliveira
affiliation: Heinrich Heine University Düsseldorf
status: example
venue: ICLR
paper_year: 2025
paper_url: https://arxiv.org/abs/2509.18480
paper_title: "SimpleFold: Folding Proteins is Simpler than You Think"
paper_authors: [Wang et al.]
# code_url:
# project_url:
bibliography: simpleFold.bib
tikzjax: true
mermaid:
  enabled: true
  zoomable: false
toc:
  - name: Motivation
  - name: Background
  - name: Core Idea
  - name: How It Works
  - name: Results
  - name: Limitations
  - name: Takeaways
at_a_glance:
  problem: "SOTA protein folding models rely on hand-designed, compute-heavy components and it is unclear whether these modules are really needed"
  key_idea: "Treat protein folding as a sequence-conditioned generative task and train a general-purpose transformer with flow matching, scaled to 3B parameters."
  why_it_matters: "SimpleFold gets close to AlphaFold2 without its hand-designed components, but still falls behind on the harder of the two main benchmarks. This means that SimpleFold so far only partly confirms Sutton's Bitter Lesson."
---

## Motivation
Proteins are chains of amino acids and the respective arrangement of these amino acids determines the 3D structure a protein folds into. This structure then largely decides what function
the protein possesses <d-cite key="dill_protein-folding_2012"></d-cite>. Many medications work by binding to a specific protein, which is only possible because of its structure. Up until recently, however,
it was an expensive and difficult task to exactly determine the 3D structure of a protein.

{% comment %}
{% capture protein_labels %}<span class="mol-label" data-at="ligand" data-color="--mol-ligand">Imatinib</span>{% endcapture %}
{% include seminar/molecule.liquid src="/assets/img/simplefold/2hyy-assembly1.cif" alt="Ribbon model of the human Abl kinase domain with the drug imatinib bound in a pocket of the protein" style="cartoon,spacefill:ligand" content=protein_labels caption="**Figure 1 · A protein and its drug.** A chain of 273 amino acids folds into a specific 3D shape: helices in the accent color, strands in amber, loops in gray. The cancer drug imatinib (green) fits into a pocket of this shape. Drag to rotate. Experimental structure of the human Abl kinase domain, PDB entry 2HYY. <d-cite key='Cowan-Jacob:ba5102'></d-cite>" %}
{% endcomment %}

With the release of AlphaFold2 in 2021 everything changed. It made accurate structure predictions a lot easier and therefore drastically increased the number of proteins for which we have a reliable predicted structure. It relies on hand-designed, compute-heavy components such as multiple sequence alignments, pair representations and triangular updates <d-cite key="jumper_highly_2021"></d-cite>. All these components contain domain knowledge in the form of our understanding of how proteins fold. SimpleFold asks whether these components were ever necessary. This reminds of Sutton's Bitter Lesson that in the long run, general methods that scale with compute and data beat methods built on human domain knowledge<d-cite key="sutton_bitter_2019"></d-cite>. So is Protein Folding the next example ?


{% include seminar/paper-at-a-glance.liquid %}

## Background

### What is Flow Matching? 
Flow Matching at its core is a method for generative modeling similar to diffusion models you might know from text to image generation. We train a neural network to transform a known distribution (e.g. a Gaussian) into the distribution we want to sample from. The problem is we don't know this distribution, but we do have data points from this distribution: our training data! So how does Flow Matching perform this transformation? 

Imagine two points in a 1D space, $ x_0= 2$ and $x_1 = 6$. $x_0$ is our random starting point sampled from our known distribution and $x_1$ is a data point from our target distribution. We call $x_0$ noise, because it contains no information about the data. So what would be the simplest way to go from $x_0 \text{ to } x_1$? A straight line:

$$x_t = t\,x_1 + (1-t) \, x_0 $$

$t$ describes the time that passed on our way from $x_0 \text{ to } x_1 $ with $t\in[0,1]$. That means at $t=0$ we are at our starting point, at $t=1$ we arrived at our destination $x_1$ and at $t=0.5$ we are at $x_{0.5} = 4$ so exactly in the middle of the line. Now it might be interesting to know how fast we move on that line towards our destination:

$$\frac{d}{dt}x_t = x_1 - x_0 $$

For our example, this gives a velocity of $v = 6 - 2 = 4$. That means that if we raise $t$ by 0.1, or rather if 0.1 time units pass, $x_t$ moves 0.4 units closer to $x_1$. 

So what do we need a neural network for? The formula stays just as simple in higher dimensions, so that is not the reason. The answer is we can only compute the velocity like this if we know our target $x_1$. When we want to generate new data, we only have our random starting point $x_0$ and no target. Here comes the neural network into play. We train a network $v_\theta (x_t,t)$ so that it predicts a velocity at any point $x_t$ at any time $t$. This is what's called a vector field. If we now let this vector field move our starting point $x_0$ through time and space we arrive at a new, based on our training data, plausible data point. This movement is called the "flow" that Flow Matching is named after<d-cite key="lipman_flow_2023"></d-cite>.

However during training we know the target $x_1$ which turns this into a simple regression problem. We take a data point $x_1$, sample our random noise point $x_0$ and a random time $t$. Then we can use the formula from above to compute $x_t$. We plug $x_t$ and $t$ into our network and it tries to predict the velocity. Because we know $x_0$ and $x_1$ we can compute the real velocity and compare it with the model's prediction:

$$
\mathcal{L} = \mathbb{E}_{x_0, x_1, t}\left[\,\lVert v_\theta(x_t, t) - (x_1 - x_0) \rVert^2\,\right]
$$

$\mathbb{E}$ is the expected value. Here it simply means that we minimize the average error over many random combinations of data points, noise and times. 

But there is a problem: the model only sees $x_t$ and $t$ and neither the start nor the end point. Let's add a second pair to our example from the beginning: $x_0 = -2$ and $x_1 = 10$. At $t = 0.5$, both lines pass through exactly the same point, but their velocities are very different:

| Start $x_0$ | Target $x_1$ | Position at $t=0.5$ | Velocity |
| :---------: | :----------: | :-----------------: | :------: |
|      2      |      6       |        **4**        |    4     |
|     −2      |      10      |        **4**        |    12    |

<figure class="seminar-figure">
<div class="seminar-tikz" role="img" aria-label="Position over time for two straight lines, from 2 to 6 and from minus 2 to 10. They cross at time 0.5 and position 4.">
  <script type="text/tikz">
    \begin{tikzpicture}[>=stealth,every node/.style={font=\sffamily\small}]
    \draw[->] (0,-1.2) -- (0,5.6) node[above] {position $x_t$};
    \draw[->] (0,-1.2) -- (7,-1.2) node[right] {$t$};
    \draw (0,-1.1) -- (0,-1.3) node[below] {$0$};
    \draw (3,-1.1) -- (3,-1.3) node[below] {$0.5$};
    \draw (6,-1.1) -- (6,-1.3) node[below] {$1$};
    \draw[very thick] (0,1) -- (6,3);
    \draw[very thick,dashed] (0,-1) -- (6,5);
    \fill (0,1) circle (.08) node[left] {$2$};
    \fill (0,-1) circle (.08) node[left] {$-2$};
    \fill (6,3) circle (.08) node[right] {$6$};
    \fill (6,5) circle (.08) node[right] {$10$};
    \fill (3,2) circle (.12);
    \node at (3,2.6) {$4$};
    \node at (4.9,2.2) {$v=4$};
    \node at (4,4) {$v=12$};
    \end{tikzpicture}
  </script>
</div>
<figcaption><strong>Figure 1 · Same point, different velocities.</strong> The two training lines from our example cross at t = 0.5 and position 4. The slope of each line is its velocity. A network that only sees the position and the time cannot tell which line it is on. Own illustration.</figcaption>
</figure>
Due to the nature of the mean squared error (MSE) the model learns to predict the average velocity at $x_t$ and $t$, so in this example it would predict $v=8$. If we follow this velocity in one big step, we land at $4 + 0.5 \cdot 8 = 8$, right between the two targets and not at a real data point.

The solution is to take many small steps starting from $t=0$ (our random noise) and ask the network after each one for the updated velocity:

$$x_{t+\Delta t} = x_t + \Delta t \cdot v_\theta(x_t, t)$$

At the beginning, both targets are still possible, so the predicted velocity is a compromise between both. But with every step, one of them becomes more likely and the velocity points more and more clearly towards it. In the end, we arrive at $6$ or $10$, and not somewhere in between.
<aside class="seminar-sidenote" aria-label="Symmetry edge case">
<p><strong>What about landing right at $(4, 0.5)$ with small steps?</strong> Under a symmetric Gaussian distribution, only the starting point $x_0 = 0$ stays on that line and ends up at $8$. Since the distribution is continuous, sampling $x_0 = 0$ has probability zero.</p>
</aside>
#### Try different amounts of steps
Consider this 2D data set in the shape of two moons. You can see how the big red dot starts as pure noise and follows the vector field unitl it becomes a new plausible data point. By changing the amount of steps you can see how much the result changes. 
<figure class="seminar-figure" id="fm-flow2d">
<style>
#fm-flow2d svg { display: block; width: 100%; height: auto; cursor: crosshair; color: var(--global-text-color, #222); border: 1px solid var(--global-divider-color, #ccc); border-radius: 6px; }
#fm-flow2d .fm-controls { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; margin-bottom: .75rem; font-size: .9rem; }
#fm-flow2d .fm-controls label { display: flex; align-items: center; gap: .5rem; margin: 0; }
#fm-flow2d .fm-time { flex: 1 1 14rem; }
#fm-flow2d .fm-time input { flex: 1; min-width: 6rem; }
#fm-flow2d button, #fm-flow2d select { font: inherit; color: inherit; background: var(--global-bg-color, #fff); border: 1px solid currentColor; border-radius: 4px; padding: .3rem .7rem; }
#fm-flow2d button { min-width: 4.5rem; cursor: pointer; }
#fm-flow2d output { font-variant-numeric: tabular-nums; min-width: 11rem; }
#fm-flow2d [data-fm="hero"], #fm-flow2d [data-fm="stops"] { fill: #d1495b; }
#fm-flow2d [data-fm="trail"] { stroke: #d1495b; }
#fm-flow2d [data-fm="cloud"] { fill: #2f7fb8; }
</style>
<div class="fm-controls">
<button type="button" data-fm="play">Play</button>
<button type="button" data-fm="new">New starting point</button>
<label>Steps <select data-fm="steps"><option>1</option><option>2</option><option>5</option><option selected>20</option><option>100</option></select></label>
<label class="fm-time">Time <input type="range" data-fm="time" min="0" max="1000" value="0"></label>
<output data-fm="readout">t = 0.00, step 0 of 20</output>
</div>
<svg data-fm="plot" viewBox="0 0 720 520" role="img" aria-label="A cloud of random points follows a field of arrows and ends up on two crescent-shaped groups of data points. One highlighted point shows its path step by step.">
<path data-fm="field" fill="none" stroke="currentColor" stroke-width="1.1" opacity=".3"/>
<path data-fm="data" fill="none" stroke="currentColor" stroke-width="1.3" opacity=".5"/>
<path data-fm="cloud" opacity=".6"/>
<path data-fm="trail" fill="none" stroke-width="2.5" stroke-linejoin="round"/>
<path data-fm="stops"/>
<path data-fm="hero" stroke="#fff" stroke-width="2"/>
</svg>
<noscript><p>This figure needs JavaScript. With many steps, the random points end up on the two crescents. With a single step, all of them land on the same spot between the crescents: the average of the data.</p></noscript>
<figcaption><strong>Figure 3 · From noise to data, step by step.</strong> Crosses are data points, blue dots start as random noise, and the arrows show the velocity field at the current time. The large red dot is a single sample, with a small dot for every step it has taken. Click anywhere in the plot to choose its starting point. When you set the step-number to 1 you can see that every point ends at the same destination: the average of all data points, where there is no data at all. The velocity field is computed exactly for this toy dataset, no network was trained. Own illustration.</figcaption>
</figure>
<script src="{{ '/assets/img/simplefold/flow-matching-2d.js' | relative_url }}" defer></script>
It's also worth noticing that the change from 20 to 100 steps is only marginal, although we multiplied the amount by 5.

### AlphaFold2 and its components
AlphaFold2<d-cite key="jumper_highly_2021"></d-cite> achieves remarkable performance in protein folding, so let's take a peek at some of its key components to get a better understanding of how human domain knowledge is built into the model. 

**Multiple sequence alignment (MSA):** The same protein exists often just slightly modfied in many different organisms. In order to analyze these small differences, Alphafold2 searches for such related sequences in huge dataabases and stacks them vertically above each other. This makes it easier to evaluate if two or more amino acids tend change together which indicates that they are located close or even next to each other in the 3D structure.

**Pair representation:** AlphaFold2 saves a vector with information (the information from MSA included) for every pair of amino acids in the current protein. This means that for a protein with 200 amino acids it has to save $200^2 = 40.000$ vectors which have a higher dimension themselves. 

**Triangle updates:** These try to further improve the information saved in the pair representation table. It compares every pair of amino acids with every other possible amino acid e.g read (A,B) and (B,C) from the pair represenation table and update (A,C) with the derived information, repeat this for every amino acid B. The underlying idea is that when A is close to B and B is close to C then A and C can't be far apart.

All three components contain domain knowledge about evolution and geometry. Although they make this impressive perfomance possible, they also come at the cost of a lot of compute and memory, especially for long proteins.

You can probably imagine that searching through huge protein databases for an MSA is really time-consuming. Of course, that raises the question of whether there is a shortcut.

### ESM2 and protein Language models
ESM2<d-cite key="lin_evolutionary-scale_2023"></d-cite> proposes such a shortcut. It is a transformer-based Language Model(LM) but instead of words its tokens are amino acids, but there is another important difference. In the GPT-like models you might know each token only sees the previous tokens, so it also only gets information of the previous tokens via attention. In ESM2 every token see's all other tokens so it also gets information via attention of all other tokens. This makes sense for proteins because two amino acids might be far apart in the in chain but close or even next to each other in the 3D.

ESM2 is trained with a simple task: in an amino acid chain some amino acids get hidden and it has to guess them. To get better at guessing it has to learn similiar information to what MSA provides. For each amino acid, it returns a vecotr of numbers (also called embedding) in which this knowledge is encoded. 

The training of ESM2 is expensive but it happends only once and after that a fast pass through the model replaces the database search for a new protein. One model that does exactly this is ESMFold<d-cite key="lin_evolutionary-scale_2023"></d-cite>: it replaces the MSA with ESM2, but keeps the pair representation and triangle updates. We will look into its perfomance later on.


## Core Idea

SimpleFold<d-cite key="wang_simplefold_2026"></d-cite> treats protein folding as a generative problem similiar to Text-to-Image models. The authors argue that this generative approach fits protein folding better than the deterministic approach of models like AlphaFold2 because proteins are flexible: the same sequence can have different 3D structures. 

Just like in Text-to-Image models there is a prompt and an output.
{% include seminar/callout.liquid kind="idea" content="The the amino acid sequence is the prompt and the 3D structure is the image. $x_1$ contains all the 3d coordinates of all atoms of the protein" %}

Remember the Flow Matching model formula? For SimpleFold it almost stays the same:

$$
v_\theta (x_t,t) \rightarrow v_\theta(x_t,s,t)
$$

Here just as before $x_t$ is the position of our noise sample at time $t$, but instead of single number like before it now contains the 3D coordinates of all the atoms of all the aminco acids in the protein. Every point in this high-dimensional space is one arrangement of all atoms of the protein. Most of these arrangements make no physical sense, so the flow moves us to a plausible protein structure. $s$ is now the amino acid sequence as an additional input. 

Similar to ESMFold, SimpleFold replaces MSA with ESM2. But it also doesn't use pair representation or triangle updates and relies solely on regular transformer blocks.

## How It Works

{% capture explanation_figure %}
<div class="seminar-diagram" role="img" aria-label="Questions are compared with keys to obtain relevance weights; the weights combine values into contextual information.">
  <div><strong>Queries + keys</strong><span>Compare relevance</span></div><span aria-hidden="true">→</span><div><strong>Weights + values</strong><span>Combine information</span></div><span aria-hidden="true">→</span><div><strong>Context</strong><span>Represent the input</span></div>
</div>
{% endcapture %}
{% include seminar/figure.liquid wide=true neutral_background=true content=explanation_figure caption="A schematic explanation of attention, created for this template. It describes information flow rather than a measured experimental result. Based on the mechanism in Vaswani et al. (2017)." %}

For your own image, use the same component with `src` and `alt`:

```liquid
{% raw %}{% include seminar/figure.liquid src="/assets/img/your-article/mechanism.webp" alt="Describe the mechanism" layout="l-page-outset" caption="Explain the adaptation and cite its source." %}{% endraw %}
```

Mermaid is optional and uses the existing chart plugin:

```mermaid
flowchart LR
    A[Scientific question] --> B[Mechanism]
    B --> C[Evidence]
    C --> D[Interpretation]
```

## Results

Describe the experimental comparison and explain its meaning. Name the metric, baseline, and evaluation setting before drawing a conclusion.

| Question                 | Evidence to discuss                |
| ------------------------ | ---------------------------------- |
| Does the mechanism help? | Relevant baseline and ablation     |
| Where does it fail?      | Error analysis and unseen settings |

## Limitations

{% include seminar/callout.liquid kind="critical" content="Separate demonstrated performance from assumptions about clinical usefulness. Identify which evaluation would be needed to bridge that gap." %}

Use a footnote for a brief aside.<d-footnote>Keep essential reasoning in the main text.</d-footnote>

## Takeaways

{% include seminar/callout.liquid kind="takeaway" content="State the main mechanism, the strongest evidence, and the most important remaining limitation." %}
