# Project10
Note: See Project08 and 09 READMEs for descriptions of HMM setup, Viterbi, and Forward-Backward algorithm classes and functions

Here we expand upon our Forward-Backward algorithm by implementing Baum-Welch, a special case of the Expectation Maximization algorithm. 

Baum-Welch is an unsupervised learning algorithm that estimates model parameters without labeled data. 

### Core concepts:
* Maximum likelihood to increase the observation probability
* Iteration to improve estimates
* Convergence when probability stops changing

### Key feature: 
* Baum Welch guarantees that likelihood will never decrease. 


#### Dependencies
python 3.12
#### Imports
numpy



### Steps:
0. initialize random guess, weighted or unweighted
1. E-step: Use Forward, Backward, and Forward-Backward algorithms to get the expected state and transition
2. Replace emission counts
3. Replace transition counts
4. Sum everything to give expected count for each set of probabilities
5. M-Step: Normalize expected counts by row totals to update the model
6. Convergence: the updated model increases the likelihoods, repeat until probability stops changing

The E step uses the current model parameters. The M-step calculates new parameters. 
Once M-step finished, the current parameters are replaced with the new parameters 
and the next iteration begins until reaching convergence. 

### Formulas:
Notation:
- $N$ = sequence length, $K$ = number of states
- $O_t$ = observed symbol at position $t$
- $\pi_i$ = initial probability of state $i$
- $a_{ij}$ = transition probability from state $i$ to state $j$
- $b_j(k)$ = probability that state $j$ emits symbol $k$
- $\alpha_t(i)$, $\beta_t(i)$ = forward and backward probabilities (from Project 09)

Gamma, the posterior probability of each state at each position:
- $$\gamma_t(i) = \frac{\alpha_t(i)\,\beta_t(i)}{P(O)}$$

Xi, the probability of state i at t and state j at t+1:
$$\xi_t(i,j) = \frac{\alpha_t(i)\, a_{ij}\, b_j(O_{t+1})\, \beta_{t+1}(j)}{P(O)}, \quad t = 0, \dots, N-2$$

Log-space version our code uses to avoid underflow on long sequences:
$$\log \xi_t(i,j) = \log \alpha_t(i) + \log a_{ij} + \log b_j(O_{t+1}) + \log \beta_{t+1}(j) - \log P(O)$$

M-step updates, with sums pooled over all sequences and pseudocount c:
$$\pi_i = \frac{\sum_{\text{seqs}} \gamma_0(i) + c}{\sum_{i'} \left(\sum_{\text{seqs}} \gamma_0(i') + c\right)}$$

$$a_{ij} = \frac{\sum_{\text{seqs}} \sum_{t=0}^{N-2} \xi_t(i,j) + c}{\sum_{j'} \left(\sum_{\text{seqs}} \sum_{t=0}^{N-2} \xi_t(i,j') + c\right)}$$

$$b_i(k) = \frac{\sum_{\text{seqs}} \sum_{t:\,O_t = k} \gamma_t(i) + c}{\sum_{k'} \left(\sum_{\text{seqs}} \sum_{t:\,O_t = k'} \gamma_t(i) + c\right)}$$

The total log-likelihood and stopping rule:
$$\log P(\text{all sequences}) = \sum_{\text{seqs}} \log P(O)$$

Training stops when $\log P^{(\text{new})} - \log P^{(\text{old})} < \text{tolerance}$ or the iteration limit is reached.

Sanity check to verify xi:
$$\sum_j \xi_t(i,j) = \gamma_t(i)$$



### Functions:
- init_baum_welch(self)
- def e_step(self, sequences)
- def m_step(self, initial_counts, transition_counts, emission_counts, sequences)
- def baum_welch(self, sequences, iterations=500, tolerance=1e-6)


### Pseudocode
```
class BaumWelchMixin

    init_baum_welch
        state order = self.states (row number = position in this list)
        symbol order = self.alphabet (column number in emission array = position in this list)
        K = number of states, M = number of symbols
        build state_index: state name to number
        build symbol_index: symbol to number
        log_initial = array of K zeros
        for each i:
              log_initial[i] = log_init[states[i]]
        
        log_transitions = k x k array of zeros
        for each i, j:
              log_transitions[i, j] = log_trans[states[i]][states[j]]
        
        log_emissions = k x m array of zeros
        for each i, j:
              log_emissions[i, j] = log_emit[states[i]][alphabet[j]]
        
    e-step
        Pseudocode
        overall: 
        run forward and backward to get alpha and beta
        uses alpha and beta to compute the gamma (probability
        of each state at each position) and 
        the xi (probability of each pair of states at neighboring positions)
        turns gamma and xi into expected counts and adds them to running totals
        returns 3 totals  and total log-likelihood
        
        
        K = number of states, M = number of symbols
        initial_counts = K zeros
        transition_counts = K x K zeros
        emission_counts = K x M zeros
        total_log_p = 0

        for each sequence
            result = forward_backward(sequence)
            alpha, beta, gamma = result["alpha"], result["beta"], result["gamma"]
            log_px = result["log_probability"]
            total_log_p += log_px
        
            for each state i:
                initial_counts[i] += gamma[0][state i]

            emission counts
            for each position t:
                (gamma is indexed by position first, then state name: gamma[t][state])
                letter = sequence[t]
                column j = symbol_index[letter]
                for each state i:
                    emission_counts[i, j] += gamma[t][state i]

            transition counts (uses xi, the probability of state i at t and state j at t+1):
            for each position t from 0 to N-2 (stops early because xi uses t+1):
                for i in from state:
                    for j in to state:
                        log_xi = alpha[t][state i]        forward: everything up to t, ending in state i
                                + log_transitions[i, j]   moving from state i to state j
                                + log_emissions[j, symbol_index[sequence[t+1]]]
                                                           state j producing the letter at t+1
                                + beta[t+1][state j]      backward: everything after t+1, given state j
                                - log_px                  divide by P(sequence), so xi is a probability
                        transition_counts[i, j] += exp(log_xi)
        return initial_counts, transition_counts, emission_counts, total_log_p
        
        
    m_step
        overall:
        take the three count tables from e step and for each one:
            add pseudocount to every cell
            divide so each row adds up to 1, which turns counts into probabilities
            takes the log, since the rest of the code is in log space
            stores the result in the arrays and in the dicts that forward_backward reads

        initial_counts += pseudocount
        initial_probs = initial_counts / sum of intial_counts

        transition_counts += pseudocount
        transition_probs = transition_counts / row sums
            (sum(axis=1) adds up each row; keepdims=True keeps the shape so
             each row is divided by its own total)

        emission_counts += pseudocount
        emission_probs = emission_counts / row sums (same as transitions)
        
        self.log_initial = log(initial_probs)
        self.log_transitions = log(transition_probs)
        self.log_emissions = log(emission_probs)

        for each i, state:
            log_init[state] = log_initial[i]
        for each i, from_state:
            for each j, to_state:
                log_trans[from_state][to_state] = log_transitions[i, j]
        for each i, state:
            for each j, letter:
                log_emit[state][letter] = log_emissions[i, j]
        
        
    baum_welch
        init_baum_welch()
        for each iteration up to max
            counts and log_p = e_step(sequences)
            if log_p went down: warn
            if improvement < tolerance: stop
            m_step (counts)
            previous_log_p = log_p
        convert final parameters back to plain probability

        returns: {"log_probability": final log-likelihood,
                    "iterations": number of iterations run}
        trained parameters are stored in self.initial_probabilities, 
                                         self.transition_probabilities, and
                                         self.emission_probabilities
        a decrease in log-likelihood prints a warning; with a small pseudocount this usually means a bug


```

### Outputs:
All runs use the five example sequences (45 letters) and the handout's starting
parameters, with a pseudocount of 0.001 unless noted.

### E-step check
Each position contributes exactly 1 count, split between the states, so the
count totals must match the data:

| Count table | Sum | Expected |
|---|---|---|
| Initial | 5.0 | 5 (one start per sequence) |
| Transition | 40.0 | 40 (8 transitions × 5 sequences) |
| Emission | 45.0 | 45 (one per letter) |

Log-likelihood with the starting parameters: **-62.415**

### One EM iteration
One M-step raised the log-likelihood from -62.415 to -62.234 (+0.181).
Every row of the updated probabilities sums to 1.

### Full training run
Converged after **488 iterations** with a final log-likelihood of **-60.464**,
with no decreases.

Initial probabilities:

| H | L |
|---|---|
| 0.9995 | 0.0005 |

Transition probabilities:

| from \ to | H | L |
|---|---|---|
| H | 0.629 | 0.371 |
| L | 0.488 | 0.512 |

Emission probabilities:

| state | A | C | G | T |
|---|---|---|---|---|
| H | 0.431 | 0.418 | 0.151 | 0.0002 |
| L | 0.0007 | 0.021 | 0.396 | 0.583 |

The learned states don't match their names. H mostly emits A and C, and L mostly
emits G and T, so the model split the letters differently from "high GC" vs.
"low GC." The labels came from the starting guess, and Baum–Welch only finds two
groups that fit the data. The initial probability of H is almost 1 because all
five sequences start with A, C, or G, which H explains well. With only five
starts, this is likely overfitting.

### Pseudocount comparison

| Pseudocount | Final log-likelihood | Iterations | Notes |
|---|---|---|---|
| 0.001 | -60.464 | 488 | converged, no decreases |
| 1 | -62.239 | 4 | log-likelihood decreased at iteration 3 by 0.001; training stopped |

With a pseudocount of 1, each M-step maximizes the likelihood plus a pull toward
equal probabilities, so the raw likelihood can drop slightly. Our stopping rule
treats a decrease as convergence, so this run stopped after 3 M-steps and its
parameters stayed close to the starting guess.


## Design decisions

**Arrays for the Baum-Welch math, dicts kept for forward-backward.**
`init_baum_welch` converts the log-space dicts from `HMMSetup` into NumPy arrays,
with `state_index` and `symbol_index` mapping names to row and column numbers.
The count tables and normalization use arrays, but we reused the Project 09
`forward_backward` (which reads the log dicts) instead of rewriting it.
Because of that, `m_step` updates both the arrays and the log dicts each
iteration; without the dict update, the next E-step would keep using the old
parameters.

**Log space.** All probabilities are stored as logs, so products become sums
and long sequences don't underflow to 0. This matches the approach in
Projects 08 and 09. In the E-step, xi is computed as a sum of logs and
converted back with exp before being added to the counts.

**Pooling counts across sequences.** Each sequence's expected counts are added
to one set of totals before the M-step, rather than estimating parameters per
sequence and averaging them. Pooling weights each sequence by how much data it
contributes.

**Pseudocount of 0.001, as a class attribute.** It is added to all three count
tables before normalizing, to prevent zero probabilities. It can be changed per
model with `hmm.pseudocount`. We chose a small value because it prevents zeros
while barely changing the estimates, and it keeps our decrease check meaningful.
With a pseudocount of 1, the log-likelihood dipped at iteration 3 and our
stopping rule ended training early (see Outputs). The trade-off is that 0.001
allows extreme estimates on this small dataset, like the near-zero emission
probabilities.

**Not changing the input dicts.** At the end of `baum_welch`, the trained
parameters are written to new plain-probability dicts instead of editing the
ones passed in, so the original starting values stay unchanged.

**`init_baum_welch` is called from `HMMSetup.__init__`.** This means
`HMMSetup` only works when combined with `BaumWelchMixin`, so the model should
always be created through `HiddenMarkovModel`.



### Successes
- All three of us wrote our own implementation of Baum-Welch, which let us compare approaches before merging. Mara's version stored the log values in dictionaries for the E-step and used NumPy arrays to normalize in the M-step; Katelyn's converted the parameters to arrays for the Baum-Welch match while keeping the dictionaries in sync for forward-backward; Trivedi's used dictionaries instead of NumPy arrays for the entire implementation. The merged version combined Katelyn and Mara's codes and explanations. Here is a link to Trivedi's notebook containing his implementation
https://github.com/Trivsss73/BINF6250_08/blob/Trivedi_project10/project10/project10DT.ipynb

- Our project 09 code could be reused without changes. `forward_backward` already returned alpha, beta, gamma, and the log-likelihood, so the E-step only had to build on its output

- We tested each function before building the next one: the expected counts summed to the right totals (5 initial counts, 40 transitions, 45 emissions for 5 9-letter sequences), one M-step raised the log-likelihood, every row of the updated probabilities summed to 1, the full run converged after 488 iterations, with the log-likelihood increasing every iteration

- comparing pseudocounts of 0.001 and 1 gave us a concrete example of one of the assignment questions: with a pseudocount of 1, the log-likelihood decreased slightly, because pseudocounts change what each M-step maximizes

- - Having worked together across multiple projects prior to Project08-10, we all understand each others coding process and are able to effectively read each other's code, understand design choices, and explain points of confusion even with the different implementations. We work together very well, which has made the HMM algorithms a great learning experience

### Struggles
- telling gamma and xi apart and understanding which count tables need which (initial and emission come from gamma because each is about one position, while transition counts need xi since they're about 2 neighboring conditions)
- indentation and nesting: loops placed inside other loops by mistake silently multiplied the counts with no error message; sum checks caught this problem
  
- implementations stored values differently (plain vs log, dicts vs arrays) so pieces couldn't be swapped between versions directly
  
- pseudocount and stopping rule interacted with pseudocount of 1
  
- Time constraints on each member made regular meetings difficult, and this is likely why our implementations diverged when our previous algorithms stayed relatively consistent throughout.  


### Personal Reflections
#### Group Leader: Katelyn
This project was trickier to understand than Forward-Backward, mostly because of the number of formulas involved. Keeping track of gamma, xi, the expected counts, and how each one feeds into the M-step took longer than in previous projects. The primer that was posted helped; so did using Claude to walk through examples and go through each part of the algorithm step by step, such as working out by hand how one position's count gets split between the states before writing the code for it. Meeting with the group beforehand to decide which functions we wanted to write was helpful because it kept our implementations headed in the same direction even though we wrote them separately. This was the first assignment where all three of us used noticeably different implementations, and comparing them was useful. Looking at my group members' code showed me other ways I could have done the same steps.

#### Other Member: Trivedi
I worked through one full round of Baum-Welch by hand using the 12-exon example from the slides: the forward and backward tables, how confident the model is in each state at each exon, the chance of each move between neighboring exons, and then the expected counts and new probabilities. Seeing the log-likelihood go from -8.342 to -8.138 after one round made it click that Baum-Welch is just counting, except each exon splits its count between the states instead of giving it all to one. The part that took me longest was the transition counts, since they need the pair of neighboring positions and can't come from the single-position confidences alone.
I built my version with dictionaries all the way through, one section at a time. The arrays version makes more sense and is faster only if we use more than 4 states I believe. My version adds a few things on top of the basic loop: random starting guesses using numpy's Dirichlet sampler, restarts that keep the best run, a function to make sequences from a known model, and matching learned states to true states with the Hungarian algorithm, since the labels can come out swapped. The restarts are the same idea as running k-means several times from different starts and keeping the best one, which I used in my previous machine learning course. On the project's example data, 8 of 10 restarts reached the same best log-likelihood and 2 got stuck lower, so one run from one guess isn't enough to trust. 
I also faced quite some issues with recovery parameter section in my approach, Claude helped me understand it but I will be honest that I did not completely understand so I will be revisting that part again after the finals week to have more concrete understanding. This was very challenging application of HMM and I got to learn new things while trying to implement it, like the Hungarian algorithm, It takes a table of costs (here, how different each learned state is from each true state) and finds the one-to-one pairing with the smallest total cost. We use it to work out which learned state corresponds to which true state, since Baum-Welch can learn the right states with swapped labels.

#### Other Member: Mara
This project was definitely harder than Viterbi or Forward-Backward, but it did clear up my prior confusion about where the labels and probabilities actually came from. It was also harder since we only had one week, unlike having two weeks for Forward-Backward, which I found much easier. The lecture notes and provided materials made the concepts clearer for me, but I still found it difficult to translate to code, even after writing pseudocode. I did find using the Greek letters to be more intuitive, despite Marcus' warnings, as that was how the primer defined things. I found that reading my teammates implementations to be very interesting because there are multiple ways to achieve similar results, and just because I elected to do it one way doesn't mean it's the only way. A full dict implementation seemed harder to do when I started planning and was deciding between dict and NumPy conversion, but reading through Trivedi's, it seems that either way is fine. Katelyn's code was most similar to mine, except how we used pseudocounts and probability retrieving from Forward-Backward, but they were able to be combined after some modifications.  


### AI Usage:
Katelyn: I used Claude (Anthropic) throughout this project to understand the algorithm by explaining Baum-Welch step by step with worked examples, had it ask questions to walk me through writing the pseudocode and code for each section, reviewed what I wrote to point out errors, and had it give me parts of code I was stuck on, such as the log-xi line and corrected loop structure in the E-step and the dictionary updates in the M-step. I also had it help me understand differences between my teammates' work, create potential test cells, and help me interpret the results. Finally, I used it to help me clean up line comments and pseudocode for the final README and notebook and draft README sections on formulas, outputs and design decisions, as well as to help me edit successes, struggles, and my reflection for clarity and grammar.

Mara: I used ChatGPT (OpenAI) throughout this project by describing my interpretation of steps 0-6 outlined in lecture and inputting my pseudocode and having it point out where I was mixing things up. After refining my pseudocode and starting to code, I would periodically check if I was on the right track, and implementing some checks to see if I had errors. No code was copy-pasted. Prompt: "Implementation of Baum Welch based on previous Forward-Backward algorithm for HMM training using NumPy" 

Dhaivat: I used Claude first to understand the alogrithm, understand what exactly are the E and M steps, what would the deliverables be? Claude was used to polish my rough code and generate tests and debugging code to confirm the output is as expected or not. It was a major help in the recovery paramaters section, It made me understand the problem at hand and countered my solutions instead suggested a mix of its and my approach. It also help me understand few parts of my teammmates code and helped me differentiate it from my implementation. 

