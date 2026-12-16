# BINF6250 PROJECT 11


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


### Section 4: plugging the model into HMM.py (attempted)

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



function read_msa(file_path):
    names = []
    seqs = []
    for line in file:
        line = line.strip()
        if line == "":
            continue
        if line starts with ">":
            names.append(line[1:])
            seqs.append("")
        else:
            seqs[-1] = seqs[-1] + line        # handles sequences split over many lines

    aligned_length = len(seqs[0])
    for seq in seqs:
        if len(seq) != aligned_length:
            raise ValueError("sequences are not the same aligned length")
    return names, seqs


function classify_columns(seqs, gap_threshold = 0.5):
    num_seqs = len(seqs)
    num_columns = len(seqs[0])
    match_count = 0
    column_labels = []

    for col in range(num_columns):
        gaps = number of seqs where seq[col] == "-"
        gap_fraction = gaps / num_seqs

        if gap_fraction < gap_threshold:
            match_count = match_count + 1
            column_labels.append("M" + str(match_count))
        else:
            column_labels.append("I" + str(match_count))   # belongs to the insert after the last match

    L = match_count
    return column_labels, L


function build_states(L):
    states = ["M0", "I0"]                       # Begin and the leading insert
    for i in range(1, L + 1):
        states += [f"M{i}", f"I{i}", f"D{i}"]
    states.append(f"M{L+1}")                    # End
    return states


function build_allowed_transitions(L):
    allowed = {}
    for i in range(0, L + 1):
        column_states = [f"M{i}", f"I{i}"]
        if i >= 1:                              # there is no D0
            column_states.append(f"D{i}")

        next_states = [f"M{i+1}", f"I{i}"]
        if i < L:                               # there is no D after the last column
            next_states.append(f"D{i+1}")

        for state in column_states:
            allowed[state] = list(next_states)  # list() makes a separate copy for each state

    allowed[f"M{L+1}"] = []                     # End goes nowhere
    return allowed


    def label_sequence(seq, column_labels, L):
    path = [("M0", None)]
    for residue, label in zip(seq, column_labels):
        k = label[1:]                               # the number part, like "2"
        if label.startswith("M"):
            if residue == "-":
                path.append((f"D{k}", None))        # gap in a match column = delete
            else:
                path.append((label, residue))
        else:
            if residue != "-":
                path.append((label, residue))       # gaps in insert columns are skipped
    path.append((f"M{L+1}", None))
    return path


def estimate_emissions(paths, seqs, L, alphabet, b=1):
    emit = {}
    for i in range(1, L + 1):
        counts = {a: 0 for a in alphabet}
        for path in paths:
            for state, residue in path:
                if state == f"M{i}":
                    counts[residue] += 1
        total = sum(counts.values())
        emit[f"M{i}"] = {a: (counts[a] + b) / (total + len(alphabet) * b) for a in alphabet}

    bg_counts = {a: 0 for a in alphabet}
    for seq in seqs:
        for residue in seq:
            if residue != "-":
                bg_counts[residue] += 1
    bg_total = sum(bg_counts.values())
    background = {a: (bg_counts[a] + b) / (bg_total + len(alphabet) * b) for a in alphabet}

    for i in range(0, L + 1):
        emit[f"I{i}"] = dict(background)            # every insert state shares the background
    return emit


def estimate_transitions(paths, allowed, alpha=1):
    counts = {}
    for path in paths:
        states = [state for state, residue in path]
        for current, nxt in zip(states, states[1:]):
            counts[(current, nxt)] = counts.get((current, nxt), 0) + 1

    trans = {}
    for state, next_states in allowed.items():
        weights = {n: counts.get((state, n), 0) + alpha for n in next_states}
        total = sum(weights.values())
        trans[state] = {n: w / total for n, w in weights.items()}
    return trans


def build_init(states):
    return {s: (1.0 if s == "M0" else 0.0) for s in states}


class ListStatesHMM(HMM):
    @hidden_states.setter
    def hidden_states(self, hidden_states):
        self._hidden_states = list(hidden_states)     # keep names whole

def pad_for_hmm(states, trans, emit, alphabet):
    full_trans = {s: {n: trans[s].get(n, 0.0) for n in states} for s in states}
    full_trans[states[-1]][states[-1]] = 1.0           # End placeholder
    full_emit = {s: emit.get(s, {a: 1 / len(alphabet) for a in alphabet}) for s in states}
    return full_trans, full_emit

def encode_states(states, ...):
    encode = {state: one_character for each state}
    rename every key in init, trans and emit with encode
    return the renamed parameters and a decode map


    ### Reflection (Trivedi)

At the start of this project I honestly didn't understand most of what was being asked. The spec jumped between MSA parsing, topology, pseudocounts and integrating with HMM.py, and I didn't have the basics to connect any of it. Because of that, most of my time went into discussing and understanding the concepts and working on the pseudocode rather than writing code. What finally helped was going back to a checklist of concepts in order and drawing two pictures: the motif1 alignment with each column marked as match or insert, and the path of VG--H through the state graph. Seeing that the path visits 5 states but the sequence only has 3 letters is what made silent states click for me. After that, labelling every motif1 sequence by hand and writing the pseudocode one function at a time made sections 1 to 3 much easier to code, and it was satisfying when our emission and transition numbers matched the worked example in the HTML notes exactly. Working through it by hand also helped me catch that the spec's claim about deletion states not counting in transitions is wrong, since V---N uses both M1 → D2 and D2 -> M3.

The hardest part was section 4. After my meeting with Marcus I had a much better idea of how decorators work, and I used the @property and setter decorators to override how HMM.py stores hidden_states in a subclass, so it would keep our state names whole instead of joining them into one string. That was one of four ways we tried to get our model through HMM.py without changing its algorithms. Each one fixed the error before it but still gave wrong paths, and the clearest sign was that the negative sequence AAAAA scored higher than the positive VGQDH. That's when I understood the problem wasn't our inputs but HMM.py's loops, which assume every state uses one letter per step. I wish we had gotten to a working version, and looking back I should have read HMM.py properly at the very start instead of leaving it until last. I'd still like to come back and try overriding forward and Viterbi for silent states, since that's the option I understand best now.


AI USAGE- Claude(anthropic) was used as tutor to understand some parts of the tutorial from HTML, the plan7 architecture, it was also used as reviewer for the logic and in our pseudocode. Test blocks were created with help of Claude, It was also used to debug functions, which I thought the right output but were silently giving out incorrect results. 
