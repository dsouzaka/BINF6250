# Project09 
Note: See Project08 README for descriptions of HMM setup and Viterbi algorithm classes and functions

Here we implement the Forward, Backward, and Forward-Backward algorithms as part of the Hidden Markov Model family of algorithms.

Forward Algorithm: adds up every path to tell us how probable the sequence is under the model
- left to right

Backward Algorithm: Computes the same probability as the Forward algorithm, but from the reverse direction
- right to left

Forward-Backward Algorithm: combines both algorithms to get the marginal probabilities of each state at each position


#### Dependencies: 
python 3.12
##### imports
- math
- from scipy.special import logsumexp

### Functions
- forward_algorithm(self, sequence): 
- backward_algorithm(self, sequence): 
- forward_backward(self, sequence): 


### Pseudocode:
```
forward_algorithm
initialization
        Same as viterbi, but no traceback pointers

        Calculation
        # log-sum-exp trick for summation of logs
        For the range of the sequence
            get the symbol at position i
            initialize score dict

            For each current state
                initialize score holder

                For each previous state:
                    calculate the candidate using the best log score from previous state plus the probability of transitioning to current state from prev state
                    append into score holder

                Do SciPi's logsumexp for normalization
                Add the emission probability

        Termination
        get final score column and LSE it
```

```
backward_algorithm
Initialization:
        Set final step to 0 since nothing beyond it
        # 0 instead of 1 because working in log space, log(1)=0

        Calculation:
        work backwards
        for the range of the sequence starting at position - 2 and iterating backwards one step until stopping at the end of the sequence
            establish the next window of the sequence at position i+1

            for the current state
                initialize list to hold values

                for the next state
                    calculate the backward candidate as
                    # log transition probability for going from current state to next state + the log emission probability for next state + the observations after that as [position plus one]
                    append these into our list

                Do logsumexp on the values
                assign the log probability for all possible next states

        Termination:
        # uses initial probabilities
        Create empty list

        For each state
            add the initial state probability, the initial emission probability, and the backward score from that state through the rest of the seq
            append into list
        logsumexp on it

        return sequence likelihood (beta) and the backward score table (beta_table) used to calculate it

```
```
forward_backward
# Bayes Theorem, log space: 
# P(pi_i = k | x) = f_k(i) + b_k(i) - P(x)

Call forward_algorithm and backward_algorithm to get the total probabilities and the score tables
check that the total probabilities for the forward and backward algorithms are equal (approx)

using math.isclose, if total probability forward  ~ total probability backward
    total probabiity
else raise exception

initialize final score table

for the legth of the sequence
    for each state
        calculate bayes theorem in log space and then exponentiate to get the confidence 
        put values intot he final score table
            
```

### Formulas
Forward:
* Initialization: alpha_1(i) = pi_i * b_i(o_1)
* Recursion: alpha_(t+1)(j) = sum[alpha_t(i)alpha_ij] * b_j(o(t+1))
* Termination: P(O|lambda) = sum(alpha_T(i))

Backward:
* Initialization: Beta(i) = 1
* Recursion: Beta(i) = sum(a_ij * b_j(o_(t+1)) * Beta_(t+1)(j))
* Termination: P(O|lambda) = sum(pi_i * b_i(o_1) * beta_1(i))

Forward-Backward
* P(pi_i = k | x) = f_k(i) * b_k(i) / P(x)


### Outputs


### Design decisions


### Successes


### Struggles


# Personal Reflections

