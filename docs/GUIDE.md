# Encrypted LLM project: a simple guide

## 1. What an LLM is (the parts that matter for us)

An LLM is a big stack of identical blocks ("layers"). For every word-piece ("token") it writes:

1. It turns the token into a list of numbers.
2. It passes those numbers through every layer. Each layer does two kinds of work:
   - **Easy work:** multiply and add (matrix multiplications). This is most of the arithmetic.
   - **Hard work:** a few "bendy" functions:
     - **softmax** decides which earlier words to pay attention to; it needs exp, max and divide;
     - **normalization** rescales the numbers; it needs a square root and a divide;
     - **activation** is a curved function such as GELU.
3. At the end it scores every possible next token, picks one, and repeats.

| Model | Layers | Size | Use for us |
|---|---|---|---|
| TinyStories-1M | 8 | 3.7M numbers | fast experiments (on this machine) |
| GPT-2 | 12 | 124M | realistic small model (on this machine) |
| Llama-3-8B | 32 | 8B | the real-world target (needs GPUs) |

## 2. The goal

The goal is for a company to run the model on our message **without being able to read the
message or the answer**. Only we hold the key.

The tool is **FHE (fully homomorphic encryption)**: maths that lets a computer add and multiply
numbers while they stay locked.

## 3. The problem, in one picture

```
normal model:     word  ->  [layer][layer]...[layer]  ->  next word        ~0.01 s
encrypted model:  word  ->  [layer][layer]...[layer]  ->  next word        ~18 s (Llama-3-8B, 8 GPUs)
```

Encrypted is about **1,000-10,000x slower**. There are three reasons:

1. **Locked numbers get "noisy"** with every multiplication. After about 20 steps they must be
   cleaned ("bootstrapping"). Cleaning is the biggest cost: 60-80% of the time.
2. **FHE can only add and multiply.** Softmax, square root and divide must be imitated with long
   polynomials. Long polynomials mean many steps, which means more cleaning.
3. **Moving numbers around inside a locked box** (rotations) is expensive too.

The key insight is that **speed is decided by how many multiplication steps ("depth") the model
needs**, because depth decides how often we must clean.

## 4. What we have already (built and measured, all in this repo)

| What | Result |
|---|---|
| Encrypted tiny language model | Output identical to unencrypted; 1.4 s per character |
| One encrypted attention step (with softmax) | Works; error 2×10⁻¹⁰; 8.5 s |
| Cost of one "cleaning" (bootstrap) on our CPU | 11.9 s; 7 GB of keys |
| Literature review (5 research tracks) | `docs/LITERATURE_REVIEW.md` |
| **Our idea:** a smarter "shift" for encrypted softmax | **43-45% less depth, no retraining** |
| Encrypted proof of the idea | **5x faster, ~4x less memory, more than twice the precision bits** (TinyStories, hardest layer); **1.5x faster** (GPT-2, hardest layer) |
| Privacy gateway (hide names/IDs, for ChatGPT/Claude) | Hides 80% of private details in 901 real prompts |

**Our idea in one line.** Encrypted softmax normally assumes the worst case for every row of
attention scores. We estimate where each row's maximum sits from cheap, exact information
(the average key, the first token). That lets softmax use far fewer correction rounds.

## 5. The process (where we start, what we do)

```
STEP 0  Start:  a normal open model (TinyStories -> GPT-2 -> bigger)
STEP 1  Measure: which "hard work" parts need the most depth?        [done: softmax]
STEP 2  Shrink depth WITHOUT retraining (our shift + gap rule)        [done: -43 to -45%]
STEP 3  Prove it under real encryption                                [done: hardest layers]
STEP 4  Do it for every layer, count total cleanings per word          [next]
STEP 5  Try more models (Pythia, Qwen, Llama-1B) and tricky inputs     [next]
STEP 6  Bigger ideas: no-cleaning decoding; several words per step     [later]
STEP 7  Write the paper                                               [target]
```

## 6. What we want to achieve (targets)

| Target | Today (literature) | Our goal |
|---|---|---|
| Softmax depth per layer | 30-60 levels | **about half** (shown) |
| Cleanings (bootstraps) per word | hundreds per layer | **clearly fewer** (to measure in step 4) |
| Speed per word, Llama-3-8B on GPUs | ~18 s | **under ~5 s** with combined tricks |
| Quality | same as original | **same as original** (no retraining needed) |
| Long-term dream | 1,000-10,000x slower than plain | **10-100x slower**, i.e. 1-10 words/s |

## 7. The paper, in one sentence

*"Encrypted softmax wastes most of its depth on worst-case guesses. Exact, almost-free shifts
remove about half of that depth, with no retraining, and make encrypted layers up to 5x
faster."*

Working title: **"Mind the Gap: Exact Zero-Depth Shifts for Max-Free Homomorphic Softmax in
LLM Inference."** Venues: CCS, USENIX Security, PoPETs (or the WAHC workshop first).

## 8. Words used here

| Word | Meaning |
|---|---|
| **Token** | A word-piece (about 1.3 per English word) |
| **FHE / CKKS** | Encryption you can compute on; CKKS is the version for real numbers |
| **Depth / level** | How many multiplications in a row; each one uses up a "level" |
| **Bootstrapping** | Cleaning the noise so we get levels back; slow |
| **Softmax** | The attention function; needs exp, max and divide, all hard under FHE |
| **Shift** | The number subtracted before softmax; our idea makes it smarter |
