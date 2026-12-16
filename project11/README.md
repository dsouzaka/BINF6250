# BINF6250 PROJECT 11
## Background
Eddy (1998) generalizes the theory behind Hidden Markov Models (HMMs) as a probability distribution over any number of sequences, with scores that sum to one, meaning the scores are constrained and any probability increase in one sequence decreases that of one or more other sequences. Because of this foundation, HMMs can have “non-trivial” optima [1]. Durbin et al (1998) describes that dynamic programming algorithms, such as Forward or Viterbi, can be used to score or align sequences, respectively, in the model [2], and they may be local or global alignments. These models can be trained, either supervised, when labels are known, or unsupervised, when labels are unknown. Unsupervised (Baum-Welch) training uses an expectation maximization algorithm, while a method, such as Gibbs sampling, may avoid local optima in this training. 

However, for more complex HMMs, there is a different maximum likelihood algorithm [1]. A profile HMM is a special case that is used to model conserved sequence motifs by taking an existing multiple sequence alignment (MSA) as input and using position-dependent gap penalties in a left-to-right manner. 

A profile here means a “description of the consensus of an MSA,” with states including “Match,” “Insert,” and “Delete.” Note that a match column is one where most sequences have a residue (here, fewer than half have a gap); the residues need not be the same, and sequences with a gap in a match column pass through a delete state [3]. Insert and delete states allow for residue insertion between columns or a deletion in the consensus residue, respectively. Insert states emit residues according to background frequencies, while the transitions into and out of each insert state are position-specific, so gap penalties can be lower in regions of the protein that tolerate insertions [1]. 

In standard alignment scoring, gap penalties are generally affine, meaning there is a large penalty for starting with the gap and smaller penalties for each subsequent gap, and each affine gap penalty is uniform throughout the sequence. In a profile HMM, transitioning from match to insert costs the log score of transitioning states, with an additional log score for each subsequent insert and then transitioning out of the insert state, whose scores are learned probabilistically through counts and normalization.

In this project, we are implementing a Profile HMM on an aligned FASTA file for amino acids to generate the most likely path through the hidden states, basing our code off of some provided resources, including a Python file, `HMM.py` , loose pseudocode, and some FASTA files. 

## Dependencies
- Python 3.12
- numpy
- pandas
- `HMM.py` (provided, unmodified)

## Imports
```python
import math
import pandas as pd
import numpy as np
from HMM import HMM
```

## Usage
1. Place `phmm_train_motif1.fasta`, `phmm_train_motif2.fasta`, and `phmm_test_sequences.fasta`
   in `project11/` (data files are not committed to the repo).
2. Open `project11/project11DTfinal.ipynb` and run all cells in order.
3. File paths are set in the first cell (`MOTIF1_PATH`, `MOTIF2_PATH`, `TEST_PATH`).

#### Notebooks
- `project11/project11DTfinal.ipynb`: the group's final notebook. Sections 1–3 build the model,
  Section 4 documents attempts to use `HMM.py` unchanged, and Section 5 is the silent-state Viterbi.
- `project11/pHMM_KD.ipynb`: Katelyn's individual version, merged into the repo, where the
  silent-state Viterbi was first written.


## Formulas and Definitions [5]
A profile HMM is a 5-tuple $\Lambda$ = (S, $\sum$, $\pi$, $A, E$)
* S = {Begin} $\cup$ {$I_0$} $\cup$ {$M_i$, $I_i$, $D_i$: $i \in$ {1, ..., L}} $\cup$ {End}, so |S| = 3L + 3
  * In our code, Begin is named $M_0$ and End is named $M_{L+1}$
  * $I_0$ holds residues before the first match column
* $\sum$: Observation Alphabet 
  * possible emissions
  * 20 amino acid residues
* $\pi$: Initial probabilities
  * Generally, $\pi$(Begin) = 1
* $A$: Transition probabilities
  * $A(s, s') = P(s \rightarrow s')$
  * Constraint: $\sum_{s'}A(s, s') = 1$ for every state except End
* $E$: Emission probabilities
  * $E$(s, $\sigma$) = P(emit $\sigma$ | s) 
  * Deletion: $E(D_i, . )$ = 1 (silent)
  * Match or Insertion: $\sum_\sigma$ $E(s, \sigma)$ = 1

A profile HMM uses:

The Viterbi algorithm to find the most probable hidden state path
* $\pi^*$ = $argmax_{\pi}$ P ($\pi$, $O|\Lambda)$
  * See project 08 for a formal description

The Forward algorithm, optionally, to compute the total likelihood over all paths
* $P(O|\Lambda)$, where $O$ is an observation sequence
    * See project 09 for a formal description

Baum-Welch algorithm to iteratively maximize $P(O|\Lambda)$
* Convergence towards a local maximum
* Training sequences $\left\lbrace O^{(k)} \right\rbrace_{k=1}^{K}$
  * See project 10 for a formal description 



## Divergence from provided pseudocode and `HMM.py`

We did not edit `HMM.py`. Every change below is in our own notebook, either by reshaping
our inputs or by replacing a method in our own code.

**Why a change was needed.** `HMM.py`'s methods assume three things a profile HMM breaks:
1. `hidden_states` is a string where each character is one state. Our states have
   multi-character names (M1, I2, D3), so the setter joins them into one long string.
2. Every state has a full row in `trans_probs` (over every state) and in `emit_probs`
   (over every letter). Our model only defines allowed transitions and emitting states.
3. Every step of `forward` and `viterbi` consumes one letter, and every state emits it.
   M0 (Begin), M(L+1) (End), and the D states are silent: they move through the model
   without consuming a letter.

**What we tried without changing the algorithms** (`project11DTfinal.ipynb`, Section 4):
- `ListStatesHMM`, a subclass that overrides the `hidden_states` property and setter
  so state names stay whole.
- `pad_for_hmm`, which fills the rows the setters require: 0 for forbidden transitions,
  an End self-loop of 1, and dummy uniform emissions for silent states.
- `encode_states`, which renames every state to one character so `HMM.py` runs as written.

These let `HMM.py` run, but its results are wrong: M0 and the D states are forced to emit
letters, End is never reached, VGH decodes as M0 M1 M2 instead of M0 M1 M2 M3 M4, and the
negative control AAAAA scores higher than the positive VGQDH. Assumption 3 can't be worked
around by changing inputs, because it is built into the loops.

**What we changed** (`project11DTfinal.ipynb`, Section 5; first written in `pHMM_KD.ipynb`):
a `viterbi` written for the profile HMM, following the same structure as `HMM.viterbi`
(log space, max over predecessors, traceback), with these differences:
- Silent D states read from the same query position and add no emission term; M and I
  states read from the previous position and add the log emission of the current letter.
- M0 (Begin) and M(L+1) (End) are explicit states: the table starts with M0 at position 0,
  and the path finishes by transitioning into M(L+1) after the last letter.
- Only allowed predecessors are considered, using `predecessors`, the reverse of
  `build_allowed_transitions`.
- Each cell stores (score, previous state, previous position), so the traceback stays at
  the same position through D states. The path is returned as a list of state names
  instead of a joined string.

This replaces the internal logic of `viterbi` for our model, which the spec asks us not to
do. We think it is necessary: no change to the inputs can make an algorithm that consumes
one letter per state per step handle states that consume none. Forward needs the same
change and has not been implemented yet.


## Outputs

**Motif1 model:** L = 3, 12 states. Emission and transition values match the worked example in
ProfileHMMs.html, e.g. P(V | M1) = 4/24, P(V | I0) = 4/33, and from M1: M2 = 4/7, I1 = 1/7, D2 = 2/7.

**Viterbi on training sequences (motif1, gaps removed):**

| Query | Path | Log score |
|---|---|---|
| VGH | M0 → M1 → M2 → M3 → M4 | −8.491 |
| VN | M0 → M1 → D2 → M3 → M4 | −6.336 |
| IAADN | M0 → M1 → M2 → I2 → I2 → M3 → M4 | −15.812 |

**Viterbi on test sequences** (all six take M0 → M1 → M2 → I2 → I2 → M3 → M4):

| Sequence | Type | Log score |
|---|---|---|
| VGEDH | positive | −15.930 |
| VGQDH | positive | −16.623 |
| IALDN | positive | −16.911 |
| AAAAA | negative | −17.604 |
| WQERT | negative | −19.801 |
| MKTRP | negative | −20.494 |

Log scores are natural logs. Every positive scores higher than every negative.



## Testing

- **Column classification:** `classify_columns` checked against the hand-labelled motif1 columns
  (`M1 M2 I2 I2 M3`, L = 3) with an assert in the notebook.
- **Parameters:** emission and transition values checked against the worked example in
  ProfileHMMs.html. Every emission row and every non-End transition row sums to 1.
- **Viterbi on training sequences:** decoding each motif1 sequence with its gaps removed recovers
  its labelled path from the alignment: VGH matches all three columns, VN uses D2 for the
  skipped column, and IAADN uses the I2 self-loop for its two extra residues.
- **Viterbi on the test set:** every positive scores higher than every negative. All six
  sequences are length 5 and share one path, so the scores, not the paths, separate the groups.
  The margin is small (0.69 between the lowest positive and the highest negative), which we
  expect from a four-sequence training set with pseudocounts of 1 over 20 amino acids.
- **Comparison with `HMM.py`:** Section 4 runs the same queries through `HMM.py`'s methods,
  which give wrong paths and score the negative AAAAA above the positive VGQDH.


## Design Decisions
- **Gap threshold:** a column is a match column if its gap fraction is < 0.5, following the spec's
  "fewer than half." The HTML notes use ≤; the two differ only at exactly 50% gaps.
- **Pseudocount:** 1 for both emissions (denominator + 20) and transitions (added to allowed moves only).
- **Insert emissions:** one background distribution from all residues in the MSA, shared by every insert state.
- **Transitions:** M, I, and D in column i can each move to M(i+1), I(i), or D(i+1), as in the spec
  (including I → D and D → I); Begin (M0) moves to I0, M1, or D1; the last column moves to End or I(L).
- **States:** 3L + 3, including I0 for residues before the first match column; the spec's example and
  its "3L + 2" leave out I0.


## Functions
- `read_msa(file_path)`: reads an aligned FASTA file and checks all sequences have the same length; returns names and sequences
- `classify_columns(seqs, gap_threshold=0.5)`: labels each column as a match or insert column; returns the labels and L
- `build_states(L)`: lists all 3L + 3 states, M0 (Begin) through M(L+1) (End)
- `build_allowed_transitions(L)`: maps each state to the states it can move to
- `label_sequence(seq, column_labels, L)`: turns one aligned sequence into its path of (state, residue) pairs
- `estimate_emissions(paths, seqs, L, alphabet, b=1)`: match emissions per column and one shared background for insert states, with pseudocount b
- `estimate_transitions(paths, allowed, alpha=1)`: transition probabilities from the labelled paths, with pseudocount alpha over allowed moves only
- `build_init(states)`: initial probabilities, 1 for M0 and 0 for every other state
- `build_profile_parameters(file_path, ...)`: runs all of the above on one MSA file
- `ListStatesHMM`, `pad_for_hmm`, `encode_states`: Section 4 attempts to run the model through `HMM.py` unchanged
- `predecessors(L)`: reverses `build_allowed_transitions`, mapping each state to the states that can move into it
- `viterbi(query, L, trans_probs, emit_probs)`: most probable state path for a query, handling silent states; returns the path and its log score


## Pseudocode

`read_msa`:
open the fasta file
make an empty list for names and an empty list for sequences
for each line in the file:
    skip the line if it is empty
    if the line starts with ">", save the name and start a new empty sequence
    otherwise, add the line to the end of the current sequence
check that every sequence has the same length as the first one
if any sequence is a different length, stop with an error
give back the names and the sequences

`columns_classify`:
count how many sequences there are
count how many columns there are
start a match counter at 0
make an empty list for column labels
for each column:
    count how many sequences have a gap in this column
    divide by the number of sequences to get the gap fraction
    if the gap fraction is below the threshold:
        add 1 to the match counter
        label this column as a match state with that number (M1, M2, ..)
    otherwise:
        label this column as an insert state with the current match counter (I0, I1, ..)
L is the final value of the match counter
give back the column labels and L


`build_states`:
start the list with M0 (Begin) and I0
for each column number from 1 to L:
    add M, I and D for that column
add M(L+1) at the end (End)
give back the list

`build_allowed_transitions`:
make an empty dictionary
for each column number from 0 to L:
    the states in this column are M and I (and D, unless it is column 0)
    the next states are M of the next column and I of this column
    also add D of the next column, unless this is the last column
    give every state in this column that same list of next states
End gets an empty list, because nothing comes after End
give back the dictionary


`Label_Sequence`:
start the path with (M0, no residue)
for each column, look at the residue and the column label:
    match column + residue  - add (M_k, residue)
    match column + gap      - add (D_k, no residue)
    insert column + residue - add (I_k, residue)
    insert column + gap     - add nothing
end the path with (M(L+1), no residue)
give back the path

`estimate_emissions`:
for each match state, start every amino acid count at 0
for each path, for each (state, residue) where the state is a match state:
    add 1 to that residue's count for that state
for each match state:
    probability = (count + b) / (total residues in that state + 20 × b)

for the background, count every residue in every sequence (gaps skipped)
background probability = (count + b) / (total residues + 20 × b)
give every insert state (I0 to IL) that same background
leave delete states, Begin and End out

`estimate_transitions`:
for each path, for each pair of neighbouring states:
    add 1 to the count for (state to next state)
for each state:
    for each allowed next state (from section 2):
        weight = count + alpha
    probability = weight / sum of the weights for this state
give back the table

build_init:
M0 gets 1, every other state gets 0

`predecessors`:
get the allowed transitions map
give every state an empty list
for each state and its list of allowed next states:
    add this state to the list of each next state it can reach
give back the dictionary

`viterbi`:
make a table with one row per position (0 to the query length), every cell starting as impossible
set M0 (Begin) at position 0 to a log score of 0
for each position, from 0 to the query length:
    for each state, left to right, skipping Begin and End:
        if it is a D state, look at its allowed predecessors at the same position
        if it is an M or I state, skip position 0; otherwise look at its predecessors one position back
        pick the predecessor with the highest score plus log transition
        for M and I states, add the log emission of the current letter
        store the score, the best predecessor, and its position
pick the best state to move into End after the last letter
follow the stored predecessors and positions back to Begin
reverse the list and give back the path and its score


## Section 4: plugging the model into HMM.py (attempted)

**What HMM.py assumes**
1. `hidden_states` is a string, and each character is one state.
2. Every state has a full row in `trans_probs` (over every state) and in `emit_probs` (over every letter).
3. Every step of `forward` and `viterbi` uses one letter, and every state emits it.

Our model breaks all three: two-character names, rows only for allowed moves and emitting states, and silent states (M0, D states, End).

**What we tried (plain English)**
```
try 1: pass our dictionaries straight in
    result: the setter joins our names into one string, sees 24 states instead of 12, crashes

try 2: subclass that keeps hidden_states as a list
    result: crashes, every transition row must list all 12 states

try 3: pad the rows
    forbidden transitions get 0
    End gets a self-loop of 1 so its row sums to 1
    silent states get a dummy uniform emission row
    result: runs, but M0 and the D states emit letters, End is never reached,
            and viterbi reverses a string of names into "0M1M2M"

try 4: rename every state to one character, use HMM.py unchanged
    result: readable paths, still wrong
            VGH gives M0 M1 M2 instead of M0 M1 M2 M3 M4
            negative AAAAA scores higher than positive VGQDH
```

## Successes
- We built the full profile HMM from an MSA without modifying `HMM.py`: column classification,
  states, allowed transitions, emissions with a shared background, and transitions with
  pseudocounts. The motif1 values match the worked example in ProfileHMMs.html.
- We documented four attempts to run the model through `HMM.py` unchanged, and used them to
  pin down exactly why its methods fail on silent states.
- We wrote a Viterbi that handles silent states. It recovers the labelled paths of the training
  sequences and scores every positive test sequence above every negative control, which fixes
  the failure from Section 4.
- Working through the problem by hand (labelling paths, checking counts) gave us a solid
  understanding of how profile HMMs work, even where we didn't finish the code.

## Struggles
- Adapting `HMM.py` to silent deletion states. Its methods assume every state emits one letter
  per step, so no change to our inputs could make them correct. Working this out took most of
  our time.
- Because of that, we didn't get past Viterbi before the deadline: a silent-state Forward, a
  `ProfileHMM` class, log-odds scoring, and exporting parameters with `to_json` are unfinished.
- Design decisions without sample output to check against, especially the pseudocount:
  whether to add it to counts (Laplace) or to probabilities, and how much it flattens the
  emissions with only four training sequences. We also had to reconcile places where the
  spec, its example, and the HTML notes disagreed (the 50% gap rule, the 3L + 2 state count,
  and which transitions are allowed).


## Personal Reflections
### Group Leader: Katelyn
Going into this project was a bit overwhelming, because it combines multiple sequence alignment, Viterbi, Forward–Backward, and Baum–Welch, and we only had a week to do it. The ProfileHMMs.html file helped me a lot in understanding the model, and I used Claude to walk me through examples and guide me through the pseudocode step by step. I wrote my own pseudocode and functions, using its prompts to point me in the right direction, and ended up combining my Viterbi function with Trivedi's overall notebook. This project was a good example of our group working together to get as much done as possible, since we were able to combine parts of each of our projects into the final notebook. I didn't have enough time to get past the Viterbi part of the profile HMM, but with more time I would follow the same process of writing pseudocode and breaking each step into functions to finish the rest, starting  ith a Forward algorithm that handles silent states the same way my Viterbi does.




### Other Member: Trivedi
At the start of this project I honestly didn't understand most of what was being asked. The spec jumped between MSA parsing, topology, pseudocounts and integrating with HMM.py, and I didn't have the basics to connect any of it. Because of that, most of my time went into discussing and understanding the concepts and working on the pseudocode rather than writing code. What finally helped was going back to a checklist of concepts in order and drawing two pictures: the motif1 alignment with each column marked as match or insert, and the path of VG--H through the state graph. Seeing that the path visits 5 states but the sequence only has 3 letters is what made silent states click for me. After that, labelling every motif1 sequence by hand and writing the pseudocode one function at a time made sections 1 to 3 much easier to code, and it was satisfying when our emission and transition numbers matched the worked example in the HTML notes exactly. Working through it by hand also helped me catch that the spec's claim about deletion states not counting in transitions is wrong, since V---N uses both M1 → D2 and D2 -> M3.

The hardest part was section 4. After my meeting with Marcus I had a much better idea of how decorators work, and I used the @property and setter decorators to override how HMM.py stores hidden_states in a subclass, so it would keep our state names whole instead of joining them into one string. That was one of four ways we tried to get our model through HMM.py without changing its algorithms. Each one fixed the error before it but still gave wrong paths, and the clearest sign was that the negative sequence AAAAA scored higher than the positive VGQDH. That's when I understood the problem wasn't our inputs but HMM.py's loops, which assume every state uses one letter per step. I wish we had gotten to a working version, and looking back I should have read HMM.py properly at the very start instead of leaving it until last. I'd still like to come back and try overriding forward and Viterbi for silent states, since that's the option I understand best now.


### Other Member: Mara
I read into Profile HMMs and put together the background cell in the notebook for us to have a quick reference using the provided resources in the module. I felt that I had a reasonable understanding of how the model works in theory, yet this project was very difficult for me to implement in the allotted time. Our group has historically done separate implementations on our own and then come together to combine them into a final version, but due to my time constraints with work and my other classes, I was unable to get as far as my group mates in my own implementation. Because Marcus had told us that documentation was more important in this project than completing it, I researched the theory behind it and put together a more in-depth background such that others with no knowledge of profile HMMs may follow along, and worked with my group members to document the working version. 

### References
1.	Eddy S. R. (1998). Profile hidden Markov models. Bioinformatics (Oxford, England), 14(9), 755–763. https://doi.org/10.1093/bioinformatics/14.9.755
2.	Durbin, R., Eddy, S. R., Krogh, A., & Mitchison, G. (1998). Biological sequence analysis: Probabilistic models of proteins and nucleic acids. Cambridge University Press. https://doi.org/10.1017/CBO9780511790492
3.	Accelrys Inc. (2001, February 5). Profile HMM analysis. https://bip.weizmann.ac.il/education/materials/gcg/hmmanalysis.html 
4.	Durand, D. (n.d.). Chapter 5 | hidden markov models. CMU School of Computer Science. http://www.cs.cmu.edu/~mstolzer/03-711/2019/Lectures/Profile_HMMs.pdf 
5. Sherman, M. (2026). Module 11: Profile HMMs, Lesson: ProfileHMMs.html. BINF6250, Northeastern University


AI USAGE
Trivedi: Claude(anthropic) was used as tutor to understand some parts of the tutorial from HTML, the plan7 architecture, it was also used as reviewer for the logic and in our pseudocode. Test blocks were created with help of Claude, It was also used to debug functions, which I thought the right output but were silently giving out incorrect results. 

Katelyn: Claude (Anthropic) was used as a tutor to understand profile HMMs, working through examples and asking guided questions so I could write my own pseudocode and functions step by step. It was also used to review and debug my code, to help adapt my `viterbi` and `predecessors` functions so they work with Trivedi's notebook (his state names and transition map), and to draft sections of the README (Divergence, Outputs, Testing, Design Decisions), which I reviewed and edited.