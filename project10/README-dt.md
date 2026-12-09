# Project10: Baum-Welch Algorithm (draft)
Note: See the Project08 and Project09 READMEs for the HMM setup, Viterbi, and forward-backward classes and functions

## Functions

New methods go in a `BaumWelchMixin`, added to the class the same way as the earlier mixins:
`HiddenMarkovModel(HMMSetup, ViterbiMixin, ForwardBackwardMixin, BaumWelchMixin)`

All counts and probabilities are dicts keyed by state names, the same as the rest of the class.

| Function | Input | Output | Data structure |
|---|---|---|---|
| `pair_confidence` | one sequence, its forward table, backward table, and log P(x) | the chance of each move at each gap between neighboring positions | list with one entry per gap (length - 1), each `{from_state: {to_state: probability}}` |
| `expected_counts` | one sequence | that sequence's expected counts and its log P(x) | dict with `"start"`, `"transitions"`, `"emissions"`, `"log_probability"` |
| `add_counts` | the running totals and one sequence's counts | the updated running totals | same shape as `expected_counts` |
| `new_parameters` | the pooled counts and a pseudocount | a new start, transition, and emission guess | three dicts, same shape as the model's input dicts |
| `baum_welch` | a list of sequences, max rounds, tolerance, pseudocount | the learned model and the training record | dict (see below) |
| `sample` | a length | a made-up sequence and its true hidden path | two lists |
| `random_model` | states, symbols, a random number generator | a random but valid start, transition, and emission guess | three dicts, made with `numpy.random.dirichlet` |

Count dicts have the same shape as the probability dicts, just holding counts:

```
start:        {"N": 0.62, "D": 0.38}
transitions:  {"N": {"N": 4.06, "D": 1.69}, "D": {"N": 1.66, "D": 3.60}}
emissions:    {"N": {"hi": 4.20, "lo": 2.12}, "D": {"hi": 2.80, "lo": 2.88}}
```

`baum_welch` returns:

```
{"init_probs": ..., "trans_probs": ..., "emit_probs": ...,
 "log_likelihoods": [one total per round],
 "iterations": number of rounds that ran,
 "converged": True if it stopped because the gain got smaller than the tolerance}
```

Changes needed in the existing code:
- `__init__` should copy the input dicts, since `baum_welch` overwrites the model's probabilities
- check which keys `forward_backward` returns, since `pair_confidence` needs the forward table, the backward table, and log P(x)

## Pseudocode

**Big picture**

```
baum_welch(sequences):
    repeat until the gain is tiny, or we hit the max number of rounds:
        for each sequence:
            run forward_backward
            work out the pair confidence
            add this sequence's expected counts into the running totals
        turn the totals into new parameters
        save them in the model and rebuild the log tables
        record the total log-likelihood
    return the learned parameters and the training record
```

**`pair_confidence`**

```
for each gap between position i and i+1:
    for each from-state:
        for each to-state:
            chance = forward[i][from] + log move(from -> to)
                   + log to-state emits the next symbol
                   + backward[i+1][to] - log P
            save e^chance
return the list of gap tables
```

**`expected_counts`**

```
run forward_backward on the sequence
start counts       = state confidence at the first position
emission counts    = for each position, add its state confidence
                     to (state, the symbol at that position)
pair tables        = pair_confidence(...)
transition counts  = add up each move over all the gap tables
return the start, transition, and emission counts, plus log P
```

**`add_counts`**

```
add every start, transition, and emission count into the totals
add log P into the total log-likelihood
return the totals
```

**`new_parameters`**

```
add the pseudocount to every count
start       = each start count / sum of start counts
transitions = each count / sum of its from-state's row
emissions   = each count / sum of its state's row
return the three new dicts
```

**`baum_welch`**

```
check every sequence
log_likelihoods = empty list
for each round up to max_rounds:
    totals = all zeros
    for each sequence:
        totals = add_counts(totals, expected_counts(sequence))
    record the total log-likelihood
    if the gain from the last round is smaller than the tolerance:
        stop, converged
    new start, transitions, emissions = new_parameters(totals, pseudocount)
    save them as the model's probabilities
    rebuild the log tables (to_log_space)
return the learned parameters and the training record
```

**`sample`**

```
pick the first state using the start chances
for each position:
    pick a symbol using that state's emission chances
    pick the next state using that state's transition chances
return the symbols and the true states
```

**`random_model`**

```
start = one Dirichlet draw over the states
for each state:
    transition row = one Dirichlet draw over the states
    emission row   = one Dirichlet draw over the symbols
return the three dicts
```

## Still to decide
- pseudocount value, and whether the start probabilities get one
- stopping rule: change in log-likelihood, change in parameters, or both, and the tolerance
- what to do if the log-likelihood drops
- update the model in place, return new parameters, or both
- pair confidence in log space or in normal probabilities
- how to match learned states to true states in the recovery test (label switching)
