# SopranosGPT: a project narrative

![The Sopranos](image.png)

_The Sopranos, for those who haven't seen_

I wanted to see how much data and training it would take for a small language model to pick up recognizable language patterns. The Sopranos gave me a narrow target: recurring vocabulary, conversational rhythms, and a world with a recognizable voice.

I wasn't trying to build a general assistant. I wanted to build the pieces myself, train something small enough to understand, and watch its text change as I changed its data.

I also wanted to see whether turning dialogue into question-and-response training examples could steer the model toward answering a prompt. That part was less successful than the loss curves initially suggested.

This is the progression: start with transcripts, investigate the tokenizer, add a much larger supply of simple English through TinyStories, adapt back to Sopranos transcripts, and try supervised dialogue fine-tuning. Along the way, I'll walk through the components that connect raw text to a generated response.

## Starting with the transcripts

I collected episode transcripts from [Springfield! Springfield!](https://www.springfieldspringfield.co.uk/) using a scraper in the repository. The preparation script normalizes Unicode and whitespace, removes zero-width characters, and joins episodes with explicit boundaries.

The split happens at the episode level: 68 training episodes, nine validation episodes, and nine test episodes in the preserved data. Keeping episodes together is a more useful separation than randomly distributing adjacent dialogue lines across training and validation.

The frozen training split contains **1,883,806 UTF-8 bytes**. With the original 2,048-token tokenizer, that becomes **963,270 token occurrences**. Those are positions in the encoded corpus, not 963,270 different vocabulary entries.

A token isn't necessarily a word. My tokenizer starts with the 256 possible bytes and learns byte-pair encoding merges from training text. Common byte sequences become reusable tokens. A word might take one token or several; punctuation and whitespace also occupy positions.

That detail affects almost every budget in the project: how many parameters go into the vocabulary, how much text fits in the context window, and how many training steps it takes to process the corpus.

## A scaling-law estimate meets a tiny vocabulary budget

A common approximation associated with [Chinchilla's compute-optimal scaling analysis](https://arxiv.org/abs/2203.15556) is about 20 training tokens per parameter. Applied mechanically to this corpus:

```text
963,270 tokens / 20 ≈ 48,164 parameters
```

That is a useful warning about how little data I had, rather than a reliable prescription for a TV-dialogue model. The original analysis studied much larger models and datasets. Replaying the same episodes for more epochs adds training exposure without adding new text.

There is also an immediate engineering problem. At hidden width 64, a 2,048-entry embedding table alone contains:

```text
2,048 × 64 = 131,072 parameters
```

That already exceeds the naive 48K estimate before adding attention or a feed-forward layer. My initial model actually had **448,704 parameters**, six transformer blocks, width 64, and a 256-token context. Input embeddings and the output vocabulary projection share weights, so I count that table once.

The scaling calculation helped frame the constraint: the transcripts were a small supply of language, and the vocabulary consumed a substantial part of a small model's capacity. It didn't tell me that a particular parameter count would learn good dialogue.

## Building the model, one component at a time

The project follows the learning approach of [Stanford CS336: Language Modeling from Scratch](https://github.com/stanford-cs336/assignment1-basics): implement tokenization, understand the transformer, write the optimizer, and build the training loop. My trained architecture is a simpler variant, rather than an exact reproduction of the assignment.

First, **embeddings** turn token IDs into vectors. Position matters, so the model adds a learned vector for each position. The checkpoints in this post use **learned absolute positional embeddings**, not RoPE. RoPE would instead apply position-dependent rotations to attention queries and keys; I didn't train these checkpoints with it.

Next, **causal multi-head attention** lets each position read earlier positions. Linear projections produce queries, keys, and values. Each head computes attention weights from query–key similarity and combines the values. A causal mask prevents a token from reading the future answer during training. Separate heads provide separate attention computations; they aren't explicitly assigned roles such as “grammar” or “speaker identity.”

A **feed-forward network** then transforms each position independently. Here it is a linear expansion, GELU, and a linear projection back to the model width. RMSNorm precedes both attention and the feed-forward network, and residual connections add their outputs back into the running representation:

```text
x = x + dropout(attention(RMSNorm(x)))
x = x + dropout(MLP(RMSNorm(x)))
```

A final normalization and vocabulary projection produce logits for the next token. Training shifts the labels by one position and minimizes next-token cross-entropy. Generation feeds a sampled token back into the sequence and repeats.

I also implemented **AdamW**, including the moving averages of gradients and squared gradients, bias correction, and decoupled weight decay. The training loop handles batches, gradient accumulation, clipping, validation, and checkpointing. The current model uses PyTorch RMSNorm and scaled-dot-product attention, so “from scratch” describes the construction and learning exercise, not a claim that every kernel is handwritten.

[Model code](../model/model.py) · [Attention](../model/attention.py) · [Tokenizer](../tokenizer/tokenizer.py) · [AdamW](../optim/adamw.py)

## Does a smaller vocabulary help?

I ran a short vocabulary/backbone pilot with approximately matched estimated training FLOPs. The cleanest starting comparison kept the transformer backbone fixed while changing vocabulary size:

| Vocabulary | Total parameters | Final validation bits per byte ↓ | Training bytes per token |
| ---------- | ---------------: | -------------------------------: | -----------------------: |
| 2,048      |          448,704 |                           3.6628 |                    1.956 |
| 1,024      |          382,144 |                       **3.5776** |                    1.808 |
| 512        |          348,864 |                           3.6071 |                    1.593 |

![Validation BPB versus estimated training compute](../study/results/validation_bpb_zoom.png)

The 1,024-token model had the best final validation result in this pilot. Shrinking the vocabulary reduced embedding and output-projection costs, but also split the text into more tokens. A fixed token context then covered fewer bytes of dialogue.

That is why I used **bits per byte**, rather than comparing token-level loss across vocabularies. Tokenizers define different prediction tasks; BPB expresses the summed prediction loss relative to the underlying target bytes.

The smaller models weren't automatically faster in elapsed time. The recorded training portions took about 88 seconds at vocabulary 2,048, 113 seconds at 1,024, and 86 seconds at 512 on the shared CPU. Estimated FLOPs don't include every operation, and these are single timing measurements, not a stable speed ranking.

I also tried moving some vocabulary capacity into the backbone. The closest parameter-matched 512-token variant reached 3.6458 validation BPB, versus 3.6628 for the original model. That's a small difference from a single seed and short training budget. The broader conclusion is that vocabulary allocation matters at this scale; this experiment doesn't establish a universally optimal vocabulary.

The generated text made the limitation obvious. One saved continuation from the original-vocabulary pilot began:

```text
Tony: What happened to the I  for to, i of the 's and , a  you
 you got  a now.
```

This is a final-budget sample from the short pilot, not a sample from the separately preserved 20-epoch legacy run. It contains familiar fragments, but it isn't coherent dialogue.

[Full pilot, controls, and samples](../study/results/report.md)

The separate 20-epoch legacy log shows training loss falling from 42.0532 on the first logged batch to 2.9965 on the last. It didn't record validation loss, so this curve can't tell me whether repeated exposure was improving generalization or memorizing the corpus. The unusually high initial loss also makes the first part of the curve visually dominant.

![Legacy transcript-only training loss, with later training enlarged](../plots/training_loss.png)

## Adding TinyStories: learning simple English first

The next stage changed the data budget substantially. I trained a larger **10,654,976-parameter** model from scratch on [TinyStories](https://arxiv.org/abs/2305.07759), a synthetic short-story dataset designed around simple English. Its stories were generated with GPT-3.5 and GPT-4. This is the synthetic data source in the documented pretraining run.

The model has 12 blocks, width 256, eight attention heads, a 1,024-wide feed-forward network, a 512-token context, and a 4,096-token byte BPE fitted on a 10,000-story training sample. The complete training split was then encoded with that fixed tokenizer.

The run processed **835,820,302 tokens in 25,508 optimizer updates**, approximately one pass through the cached training split. The effective batch was 32,768 tokens. It used BF16 autocast on an L4, a peak learning rate of 3e-4, warmup, cosine decay, and gradient clipping. The logged run duration was about **10.6 hours**; that is a run-level duration, not an isolated kernel benchmark. Final logged TinyStories validation BPB was **0.7056**.

![Learning curves across TinyStories, CPT, and SFT](../results/learning_curves.png)

Each column has its own dataset and objective. The heights aren't a scorecard for comparing stages: response-only SFT loss and whole-text CPT BPB measure different things. The plots use saved logged points without smoothing.

CPT and SFT look noisy because each point comes from a small batch of just four sequences. Some batches are easier to predict than others, especially in SFT, where a reply might be a short ‘yeah’ or a longer sentence. TinyStories averages over much more text per update, so its curve is smoother. The validation curves are steadier because they average over the held-out data. A spike in training loss doesn't necessarily mean the model is getting worse.

The TinyStories checkpoint could continue a story with grammatical sentences. Given a prefix about a rhinoceros named Roxy who loved to climb, it generated:

```text
He had a very big round shell that he liked to wear.

One day, Roxy met a little girl named Lily.
```

The grammar is better than the transcript-only pilot, but the rhinoceros has acquired a shell. Fluent local patterns don't guarantee consistent content.

Question answering was also weak. After `Question: What is 2 + 3?` and `Answer:`, the continuation wandered into:

```text
What is it like?"
Anne smiled. "It's a potion for you to help me learn."
```

I had trained a story continuation model. Writing `Answer:` in the prompt didn't supply the missing instruction-training experience.

[Complete saved TinyStories samples and sampling settings](../results/pretrain/tinystories-20261213-212225-017a1b/inference/README.md)

## Returning to Sopranos with continued pretraining

I then continued training the TinyStories weights on the Sopranos transcripts. This stage, **continued pretraining (CPT)**, kept the ordinary next-token objective over transcript text. It didn't turn transcripts into question–answer pairs.

I reused the exact TinyStories tokenizer, because changing token IDs would change the meaning of the pretrained embedding and output weights. Interestingly, that 4,096-token vocabulary encoded the Sopranos training split into **986,256 tokens**, slightly more than the 963,270 tokens from the smaller Sopranos-trained vocabulary. Vocabulary size alone doesn't determine compression: the learned merges and their match to the domain matter.

Across six recorded CPT epochs, validation BPB fell from **1.9911 at epoch 1 to 1.8491 at epoch 6**. The six epochs span two training invocations; this was continued weight training, not an exact optimizer-state resume. The preserved log doesn't include a pre-CPT baseline on this same evaluation.

![Sopranos CPT training and validation](../results/cpt/training_curves.png)

The text began to look more like dialogue. A saved CPT continuation for “I lost my keys.” was:

```text
- I just told you about your old man.
- I mean he's gonna do it.
- - I don't know.
- I'm sorry.
-
```

It has conversational fragments and turn-like structure. It doesn't meaningfully answer the prompt. That distinction became the motivation for the next stage.

## Turning transcripts into dialogue examples

For supervised fine-tuning, a script extracted exchanges with explicit dash-marked turns. It used up to three preceding turns as context and the next turn as the target reply. This produced **3,262 training examples**, 474 validation examples, and 222 reserved test examples, preserving the existing episode split.

These replies were extracted from transcripts, not generated by another language model. The labels are weak: explicit separators don't guarantee reliable speaker identities or scene boundaries, and many episodes yielded no usable pairs under the conservative extraction rules.

The prompt asked for one reply. Loss applied only to the reply and an end-of-reply delimiter; prompt tokens were masked out. This is **SFT**, distinct from CPT's loss over the transcript stream. The recorded order is TinyStories → CPT → SFT.

![Response-only SFT learning curves](../results/sft/training_curves.png)

The best response validation loss was **1.4459 at epoch 1**. Epoch 2 rose to **1.4547**, and training stopped. Those figures alone made the experiment look more successful than the outputs did.

The diagnostic evaluation separated content tokens from the reply delimiter. On 128 fixed validation examples:

| Metric with correct context | CPT initialization | After SFT |
| --------------------------- | -----------------: | --------: |
| Content loss ↓              |             2.6249 |    2.5965 |
| Content token accuracy      |              47.3% |     48.9% |
| End-marker token accuracy   |               7.0% | **98.8%** |

The delimiter accounted for **44.4% of training supervision**. Much of the visible success was learning the response format and where to stop. Content prediction improved modestly, and the free generations remained generic.

For “I lost my keys.”, the SFT model answered:

```text
I don't know what happened.
```

For “Hey Ton, where did Carm go?”:

```text
I don't know, I don't know.
```

Short answers were common in the source examples, including “yeah,” “no,” and “I don't know.” A short, plausible response can fit that distribution without using the question well.

Shuffling the context worsened content loss by 0.0494 nats/token for CPT and 0.0336 for SFT. Correct context helped both checkpoints on this diagnostic, but the SFT result doesn't demonstrate stronger use of context. These are teacher-forced measurements on a validation subset, not a conversational benchmark.

The paired CPT/SFT samples above come from the saved diagnostic prompt suite. The TinyStories and early-pilot examples use different prompts and settings, so the examples across all stages are illustrations, not a controlled generation comparison.

[Full diagnostic report and failures](../results/sft_diagnosis/README.md)

## What I learned

The experiment made the stages of learning easier to distinguish. The small transcript pilot learned fragments. Much more simple-English training produced readable continuations, with obvious consistency errors. Continued pretraining moved that model toward transcript-like dialogue. Supervised fine-tuning taught it to produce a bounded reply much more convincingly than it taught it to answer a question.

Vocabulary size was a real modeling decision, rather than just a preprocessing setting. It traded embedding capacity against sequence length, and the tokenizer that compressed one domain well didn't necessarily compress another well.

The most useful failure was the SFT result. The loss was measuring exactly the targets I had supplied, including a highly predictable delimiter. Separating content from formatting changed my interpretation of the curve.

This project doesn't yet answer the minimum data requirement for learning language patterns. The stages changed model size, data, and training budget, so they don't isolate a threshold. What they do provide is a concrete record of how this particular model's behavior changed—and why a falling loss deserves a closer look at the text.

## Where I'd go next

This made me appreciate how much varied data goes into learning language. The transcripts gave the model recurring phrases and a style, but relatively few examples of the wider world. TinyStories helped with readable English, yet the model still struggled with consistency and answering questions. More repetitions of the same episodes couldn't supply the variety they were missing.

I'd like to test that more directly: keep the model and training budget fixed, then vary how much of the data is new and how diverse it is. This project changed several things at once, so it doesn't tell me exactly how much diversity is enough.

If my goal were simply a useful Sopranos-style chatbot, though, I'd start with an existing open-weight instruction model and a system prompt with a few examples. If that wasn't enough, I'd try fine-tuning it on carefully prepared dialogue. That would let me work on the voice and behavior without also teaching the model basic English from scratch. I'd still need to compare the outputs to see whether fine-tuning actually helped.

Building this model was useful because I wanted to understand the pieces. For the chatbot itself, I'd rather start with the language ability already there.

The [repository](../README.md) includes the implementation, saved curves, experiment reports, and reproduction commands. The final adapted-model test evaluation and a uniform generation comparison across all three checkpoints remain release work; the earlier vocabulary pilot has its own separately reported test measurements.
