# Background
Eddy (1998) generalizes the theory behind Hidden Markov Models (HMMs) as a probability distribution over any number of sequences, with scores that sum to one, meaning the scores are constrained and any probability increase in one sequence decreases that of one or more other sequences. Because of this foundation, HMMs can have “non-trivial” optima [1]. Durbin et al (1998) describes that dynamic programming algorithms, such as Forward or Viterbi, can be used to score or align sequences, respectively, in the model [2], and they may be local or global alignments. These models can be trained, either supervised, when labels are known, or unsupervised, when labels are unknown. Unsupervised (Baum-Welch) training uses an expectation maximization algorithm, while a method, such as Gibb’s sampling, may avoid local optima in this training. 

However, for more complex HMMs, there is a different maximum likelihood algorithm [1]. A profile HMM is a special case that is used to model conserved sequence motifs by taking an existing multiple sequence alignment (MSA) as input and using position-dependent gap penalties in a left-to-right manner. 

A profile here means a “description of the consensus of an MSA,” with states including “Match,” “Insert,” and “Delete.” Note that a match state means that there is a residue at that position for every aligned sequence, not that they are all the same residue [3]. Insert and delete states allow for residue insertion between columns or a deletion in the consensus residue, respectively. Additionally, there is usually a “Begin” and “End” state, which may be silent, to give an entry and exit point to the path [4]. 

In standard alignment scoring, gap penalties are generally affine, meaning there is a large penalty for starting the gap and smaller penalties for each subsequent gap, and each affine gap penalty is uniform throughout the sequence. In a profile HMM, transitioning from match to insert costs the log score of transitioning states, with an additional log score for each subsequent insert and then transitioning out of the insert state, whose scores are learned probabilistically through counts and normalization. Additionally, insert residues have emission probabilities based on background frequencies, and because they are position-specific, they also account for accessible regions within a protein’s secondary structure [1]. 

In this project, we are implementing a Profile HMM on an aligned FASTA file for amino acids to generate the most likely path through the hidden states, basing our code off of some provided resourced, including a Python file, `HMM.py` , loose pseudocode, and some FASTA files. 



#### Dependencies
python 3.12


#### Imports



#### Usage



#### Formulas and Definitions [5]
A profile HMM is a 5-tuple $\Lambda$ = (S, $\sum$, $\pi$, $A, E$)
* S: Hidden states organized as columns
  * S = {Begin} $\cup$ { $M_i$, $I_i$, $D_i$: $i$ $\in$ {1, ..., L}} $\cup$ {End}
* $\sum$: Observation Alphabet 
  * possible emissions
  * 20 amino acid residues
* $\pi$: Initial probabilities
  * Generally, $\pi$(Begin) = 1
* $A$: Transition probabilities
  * $A(s, s') = P(s \rightarrow s')$
  * Constraint: $\sum_{s'}A(s, s') = 1$ for all s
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



#### Functions



#### Pseudocode



#### Divergence from provided pseudocode and `HMM.py`


#### Outputs



#### Testing



### Design Decisions
* See Notebook's markdown cell for additional considerations including:
  * pseudocount
  * gap fraction $\theta$
  * Allowed state transitions 

### Successes



### Struggles



### Personal Reflections
#### Group Leader: Katelyn


#### Other Member: Trivedi


#### Other Member: Mara
I read into Profile HMMs and put together the background cell in the notebook for us to have a quick reference using the provided resources in the module. I felt that I had a reasonable understanding of how the model works in theory, yet this project was very difficult for me to implement in the allotted time. Our group has historically done separate implementations on our own and then come together to combine them into a final version, but due to my time constraints with work and my other classes, I was unable to get as far as my group mates in my own implementation. Because Marcus had told us that documentation was more important in this project than completing it, I researched the theory behind it and put together a more in-depth background such that others with no knowledge of profile HMMs may follow along, and worked with my group members to document the working version. 


### References
1.	Eddy S. R. (1998). Profile hidden Markov models. Bioinformatics (Oxford, England), 14(9), 755–763. https://doi.org/10.1093/bioinformatics/14.9.755
2.	Durbin, R., Eddy, S. R., Krogh, A., & Mitchison, G. (1998). Biological sequence analysis: Probabilistic models of proteins and nucleic acids. Cambridge University Press. https://doi.org/10.1017/CBO9780511790492
3.	Accelrys Inc. (2001, February 5). Profile HMM analysis. https://bip.weizmann.ac.il/education/materials/gcg/hmmanalysis.html 
4.	Durand, D. (n.d.). Chapter 5 | hidden markov models. CMU School of Computer Science. http://www.cs.cmu.edu/~mstolzer/03-711/2019/Lectures/Profile_HMMs.pdf 
5. Sherman, M. (2026). Module 11: Profile HMMs, Lesson: ProfileHMMs.html. BINF6250, Northeastern University

### AI Usage:
