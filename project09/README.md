
# Project09: Forward, Backward, and Forward-Backward Algorithms
Note: See the Project08 README for descriptions of the HMM setup and Viterbi algorithm classes and functions

## Description
Here we implement the Forward, Backward, and Forward-Backward algorithms as part of the Hidden Markov Model family of algorithms. In Project 08, Viterbi found the single hidden path that best explains the observations. These algorithms answer two other questions: how likely the observations are under the model when every possible path is added up, and how confident the model is about the state at each position, given the whole sequence.

Forward Algorithm: adds up every path to tell us how probable the sequence is under the model
- left to right
- fills the same grid as Viterbi, but adds the routes into each cell instead of keeping only the best one

Backward Algorithm: computes the same probability as the Forward algorithm, but from the reverse direction
- right to left
- each cell holds the probability of everything after that position, given the state at that position

Forward-Backward Algorithm: combines both algorithms to get the marginal probabilities of each state at each position
- forward covers everything up to and including a position, and backward covers everything after it, so together they cover the whole sequence once
- dividing by P(x) gives the probability of each state at each position given the whole sequence, and the probabilities at each position sum to 1
- we stop at these posterior marginals and don't pick a single state per position (posterior decoding). That's a separate step, and it can give a path the model doesn't allow

All three work in log space, like Viterbi, so long sequences don't underflow to 0. Forward and backward add probabilities instead of taking a max, so they use a log-sum-exp helper to add log values safely.

The code adds a `ForwardBackwardMixin` to the Project 08 class, so the model is now `HiddenMarkovModel(HMMSetup, ViterbiMixin, ForwardBackwardMixin)`. The notebook `project09.ipynb` has the implementation, tests against hand-calculated values, and a demonstration on the example data from the project instructions.

## Documentation/Usage
### Setup
Requirements:
- Python 3.12
- only the built-in `math` module, no extra packages. We wrote our own `log_sum_exp` helper instead of using `scipy.special.logsumexp` (see Design decisions)

Clone the repository and switch to the project branch:

    git clone https://github.com/dsouzaka/BINF6250.git
    cd BINF6250
    git checkout project09_PR

Open `project09/project09.ipynb` in Jupyter or VS Code and run the cells in order. Run the class cells (`HMMSetup`, `ViterbiMixin`, `ForwardBackwardMixin`, `HiddenMarkovModel`) before the example and test cells. If you edit a class cell, rerun every cell below it too.

### Running the project
Create a model from the three probability dictionaries, the same way as in Project 08:

```python
init_probs = {"E": 0.6, "I": 0.4}

trans_probs = {"E": {"E": 0.8, "I": 0.2},     # trans_probs[from_state][to_state]
               "I": {"E": 0.3, "I": 0.7}}

emit_probs = {"E": {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3},     # emit_probs[state][symbol]
              "I": {"A": 0.1, "C": 0.4, "G": 0.4, "T": 0.1}}

hmm = HiddenMarkovModel(init_probs, trans_probs, emit_probs)

forward_result = hmm.forward("ATGCAA")
backward_result = hmm.backward("ATGCAA")
fb_result = hmm.forward_backward("ATGCAA")

print(forward_result["log_probability"])
print(backward_result["log_probability"])
for i, column in enumerate(fb_result["posteriors"]):
    print(i, "ATGCAA"[i], round(column["E"], 3), round(column["I"], 3))
```

Output:

```
-8.623461496768254
-8.623461496768252
0 A 0.864 0.136
1 T 0.836 0.164
2 G 0.581 0.419
3 C 0.581 0.419
4 A 0.836 0.164
5 A 0.864 0.136
```

Forward and backward get the same log P(x) from opposite ends. The last digit differs because the additions happen in a different order (see Results).

Each method returns a dict:

| Method | Keys |
|---|---|
| `forward(sequence)` | `"forward"`: the forward table, `"log_probability"`: log P(x) |
| `backward(sequence)` | `"backward"`: the backward table, `"log_probability"`: log P(x) |
| `forward_backward(sequence)` | `"posteriors"`, `"forward"`, `"backward"`, `"log_probability"` |

The forward and backward tables are lists with one `{state: log value}` dict per position, so `table[i][state]` is position i. The posteriors are regular probabilities, not logs, with one `{state: probability}` dict per position.

An empty sequence, or a symbol no state can emit, raises a `ValueError`:

```python
hmm.forward("ATGCN")
# ValueError: No state can emit symbol N at position 4.
```

### Functions
New in `HMMSetup` (shared by every algorithm):
- **`log_sum_exp(self, values)`**: adds probabilities stored as logs without underflow, by factoring out the largest value first. Returns -inf if every value is -inf.
- **`check_sequence(self, sequence)`**: raises a `ValueError` if the sequence is empty or has a symbol no state can emit. `viterbi`, `forward` and `backward` all call it, so every algorithm rejects bad input the same way.

`ForwardBackwardMixin`:
- **`forward(self, sequence)`**: fills the forward table left to right. Each cell adds up every route from the previous column with `log_sum_exp`, then adds the emission. log P(x) is the `log_sum_exp` of the last column.
- **`backward(self, sequence)`**: fills the backward table right to left, starting from 0 (log of 1) in the last column. Each cell adds up every route to the next column, with the next state's emission inside each route. log P(x) combines the first column with the start probabilities and the first emission.
- **`forward_backward(self, sequence)`**: runs forward and backward, then works out the posterior marginal of each state at each position as exp(forward + backward - log P(x)). It returns the posteriors along with both tables and log P(x), so nothing has to be recomputed.

**`HiddenMarkovModel(HMMSetup, ViterbiMixin, ForwardBackwardMixin)`** combines all three. This is the class you create.

See the Project 08 README for `__init__`, `validate`, `safe_log`, `to_log_space` and the Viterbi methods.
`

### Pseudocode:
```
Class: HMMSetup:
```
```

log_sum_exp
largest = max(values)
if largest is -inf,
    return -inf (every term is impossible)
total = 0
for each v in values:
    total += exp(v-largest)
return largest + log total

check_sequence
<...>
```

```

Class ForwardBackwardMixin
```

```

forward
check_sequence(sequence)
alpha_table = empty list (one dict per position)

position 0: Initialization
first_column = empty dict
for each state:
    first_column[state] = log_init[state] + log_emit[state][sequence[0]]
append first_column to alpha_table
    
positions 1 onward: Recursion
for each position i from 1 to len(sequence) - 1:
    symbol = sequence[i]
    column = empty dict
    for each current state:
        terms = empty list
        for each previous state:
            append alpha_table[i-1][previous] + log_trans[previous][current] to terms
            column[current] = log_sum_exp(terms) + log_emit[current][symbol]
        append column to alpha_table
    
Termination:
log_px = log_sum_exp of every value in the last column
return {"alpha": alpha_table, "log_probability": log_px}

```

```
backward
check_sequence(sequence)
L = len(sequence)
beta_table = list of L empty dicts (one per position)
        
last position: Initialization
for each state:
    beta_table[L-1][state] = 0.0   (log of 1, nothing left to observe)
        
positions L-2 down to 0: Recursion
for each position i from L-2 down to 0:
    next_symbol = sequence[i+1]
        for each current state:
            terms = empty list
            for each next state:
                append log_trans[current][next] + log_emit[next][next_symbol]
                          + beta_table[i+1][next] to terms
            beta_table[i][current] = log_sum_exp(terms)
        
Termination:
log_px = log_sum_exp of (log_init[state] + log_emit[state][sequence[0]] + beta_table[0][state]) for each state
return {"beta": beta_table, "log_probability": log_px}

```

```
forward_backward
forward_result = forward(sequence)
backward_result = backward(sequence)
alpha_table = forward_result["alpha"]
beta_table = backward_result["beta"]
log_px = forward_result["log_probability"]
        
posteriors = empty list (one dictionary per position)
for each position i:
    column = empty dictionary
        for each state:
            log_posterior = alpha_table[i][state] + beta_table[i][state] - log_px
            column[state] = exp(log_posterior)
        append column to posteriors
        
return {"posteriors": posteriors, "alpha": alpha_table, "beta": beta_table, "log_probability": log_px}

```

### Formulas
Forward:
* Initialization: $\alpha_1(i)$ = $\pi_i * b_i(o_1)$
* Recursion: $\alpha_{t+1}(j)$ = $\sum[\alpha_t(i)\alpha_{ij}] * b_j(o_{t+1})$
* Termination: $P(O|\lambda)$ = $\sum(\alpha_T(i))$

Backward:
* Initialization: $\beta(i)$ = 1
* Recursion: $\beta(i)$ = $\sum(a_{ij} * b_j(o_{t+1}) * \beta_{t+1}(j))$
* Termination: $P(O|\lambda)$ = $\sum$($\pi_i * b_i(o_1)$ * $\beta_1$(i))

Forward-Backward
* $P(\pi_i = k | x)$ = $f_k(i) * b_k(i) / P(x)$


## Outputs

### 1. Hand-calculated test ("AT", example parameters)
P("AT") was computed by hand by enumerating all four hidden paths:

| Path | Calculation | Probability |
|------|-------------|-------------|
| E → E | 0.6 × 0.3 × 0.8 × 0.3 | 0.0432 |
| E → I | 0.6 × 0.3 × 0.2 × 0.1 | 0.0036 |
| I → E | 0.4 × 0.1 × 0.3 × 0.3 | 0.0036 |
| I → I | 0.4 × 0.1 × 0.7 × 0.1 | 0.0028 |
| **Total** | | **0.0532** |

| Method | P("AT") |
|--------|---------|
| Hand calculation | 0.0532 |
| brute_force_two_letters | 0.0532 |
| forward | 0.05319999999999996 |
| backward | 0.05319999999999998 |

Individual table values also matched the hand calculation
(alpha: 0.18, 0.0468, 0.0064; beta: 0.26, 0.16, and 1 in the last column).

### 2. Forward and Backward agree
| Sequence | Forward log P(x) | Backward log P(x) |
|----------|------------------|-------------------|
| "ATGCAA" | -8.623461496768254 | -8.623461496768252 |
| "ATGCAA" × 200 (1,200 symbols) | -1697.6735794952065 | -1697.6735794951721 |

The two methods agree to within floating-point rounding, but not exactly.
On the 1,200-symbol sequence they differ by about 3e-11 in log space.
Floating-point addition is not associative, and Forward and Backward add
the same terms in different orders, so tests compare them with
math.isclose rather than ==.

On the 1,200-symbol sequence, P(x) ≈ e^-1697.67 ≈ 10^-737, below the smallest
positive float (~10^-308). Without log-sum-exp this would have underflowed to 0.

### 3. Posteriors (gamma)
For "AT", the posterior at position 1 was E = 0.880, I = 0.120.
E increased from its starting probability of 0.6 after seeing A and T,
both of which Exon emits more often than Intron.

Posteriors for every position of "ATGCAA":

| Position | Symbol | P(E) | P(I) |
|----------|--------|------|------|
| 1 | A | 0.864 | 0.136 |
| 2 | T | 0.836 | 0.164 |
| 3 | G | 0.581 | 0.419 |
| 4 | C | 0.581 | 0.419 |
| 5 | A | 0.836 | 0.164 |
| 6 | A | 0.864 | 0.136 |

At every position, the posteriors summed to 1. Confidence in Exon drops at
G and C, which Intron emits more often (0.4 vs 0.2), but stays above 0.5
because of the surrounding A/T positions and Exon's high self-transition (0.8).


### Design decisions
- We created a function in HMMSetup for the log-sum-exp conversion instead of doing it individually in each function that needed it.
- Our data structures continued the nested dictionary format that Viterbi used


## Successes
- Our Forward and Backward implementations gave the same sequence probability for every sequence we tested, within floating-point tolerance.
- For the sequence "AT", both matched the value we calculated by hand and the value from our brute-force function that adds up all 4 possible hidden paths directly. The individual values in both tables also matched our hand calculations. 
- Working in log space with log-sum-exp kept both algorithms stable on long sequences. On a 1,200-symbol sequence, the probability (about 10^-737) is too small for a regular float, but both methods still returned a valid log probability instead of -inf.
- The posterior probabilities summed to 1 at every position, checking all 3 algorithms
- We were able to reuse the HMMSetup class from Project 08 because we created it in a way that it could be added to in future projects, and we added log_sum_exp and check_sequence functions to it
- We were all able to independently write the pseudocode and discuss our understanding, and implementation for this project
  
### Struggles
- The Backward p(x) formula in the instructions was missing the first probability and first emission, which we realized after working through the hand calculation
- The group switched to alpha/beta notation halfway through the project, so we had to go through and update the functions and tests
- Communication was more limited than usual because everyone was busy over break, but instead of dividing the work, each of us wrote our own implementation and then reviewed everyone else's, and all of our implementations were extremely similar, so a success for this is that creating the final implementation was very smooth. 


# Personal Reflections
## Group Leader: Katelyn
I went home to visit my family over break, so I had less time for this project than usual. Our group decided that each of us would write our own implementation and review each other's before combining them for the final notebook. We had set up the Project 08 code so that new algorithms could be added as mixin classes, so I could add a ForwardBackwardMixin without changing the existing structure. That meant we didn't have the problem from Project 08 of having to build the base code from scratch. Forward is also very close to Viterbi, since the main change is replacing the max with a sum, so writing its pseudocode and implementation went quickly.

## Other Member: Trivedi
This was easier to approach as we had to build of the previous project notebook. I think because I was able to understand viterbi clearly, this became easier to follow through and understand. I worked out the project's example by hand on "AT" by listing all four paths. Forward, backward and the brute force sum all gave P(x) = 0.0532, and the posterior for E at the first position came out as the share of paths that start in E, which is what made posteriors make sense to me. 
Most of my time went into design choices. For underflow, we compared log-sum-exp with scaling, and looked at HMMER, which our Marcus suggested, since it uses rescaled probabilities for speed. We went with log-sum-exp so forward stays in the same log space as Viterbi and our hand values could be checked directly, and wrote our own helper using only math, with scipy's version noted as an option. Forward and backward also weren't exactly equal on the 1,200-symbol sequence (they differed by about 3e-11, from rounding), so we compare log P(x) with a relative tolerance instead of expecting an exact match.

## Other Member: Mara
Despite being busy with the holiday break and having less time than usual, this project was way easier to me than the Viterbi implementation. With no traceback, and therefore no pointers to maintain, the only real challenge was maintaining the correct indices for the calculations, but the overall logic for each algorithm was very straightforward. I also found it interesting that since Katelyn, Trivedi, and I have worked together a lot this semester, our individual implementations were actually nearly the same since we're all on the same page. I think that Project08 did a lot of the heavy lifting for this project with the setup, and the way that we did that meant that we didn't have to change anything from Viterbi setup to do this one. 


# References:
## AI Usage:
Katelyn - I used Claude (Anthropic) throughout this project. I used it to walk me through the algorithms using the ("AT") example with the example parameters while doing parts of the hand calculation myself. It helped me write the pseudocode from the steps of the algorithm and our group's Project 08 Viterbi pseudocode, and I wrote the code for each method. Claude pointed out errors and explained how to fix them. Claude also suggested moving the sequence checks from viterbi() into a shared check_sequence() method as well as adding log_sum_exp to HMMSetup. Claude wrote the test cells to check our results and compare them to the hand calculations and helped me merge multiple group members' pull requests at the same time. Finally, Claude drafted the Outputs section and helped me edit the Successes and Struggles sections.
Mara - I used ChatGPT (OpenAI) to debug some indexing errors when I started the first algorithm. 
Dhaivat - I used Claude(Anthropic) in this project mostly for getting the syntax right, drafting testing code for the functions, understand the underflow problem, and finally claude suggested a brute force check based off my calculations. It also helped me organise and strcuture the README document. 
