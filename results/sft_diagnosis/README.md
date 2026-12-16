# SFT diagnostic report

Local CPU evaluation; no training; test split untouched.

Evaluated 128 fixed validation examples. End-marker tokens are 44.4% of training supervision.

| Model | Context | Content loss | Content accuracy | Marker accuracy |
|---|---|---:|---:|---:|
| cpt | correct | 2.6249 | 47.3% | 7.0% |
| cpt | shuffled | 2.6743 | 46.7% | 7.0% |
| cpt | no_context | 2.6593 | 47.2% | 7.1% |

| sft | correct | 2.5965 | 48.9% | 98.8% |
| sft | shuffled | 2.6301 | 48.7% | 98.7% |
| sft | no_context | 2.6247 | 48.5% | 98.8% |

cpt shuffled-minus-correct content loss: **0.0494 nats/token**. Positive means correct context helps.


sft shuffled-minus-correct content loss: **0.0336 nats/token**. Positive means correct context helps.


## Most common training responses

- 76×: 'yeah.'
- 42×: 'no.'
- 21×: 'what?'
- 18×: "i don't know."
- 16×: 'all right.'
- 16×: 'hey.'
- 15×: 'thank you.'
- 13×: 'good.'
- 12×: 'i know.'
- 11×: 'okay.'

## Fixed-prompt generations

### How are you?

cpt:
```text
- Most to help me in the garden.
- Carmine.
- How are you doing? - Yeah, I was just working there.
- What 
```

sft:
```text
I don't know what happened.
```

### What happened to the money?

cpt:
```text
- Right, hey, it's not right.
- Those me over there.
- What are you doing, Ton'.
- Nah, how was I talking
```

sft:
```text
I don't know, I told you not to be a doctor.
```

### Hey Ton, where did Carm go?

cpt:
```text
- Oh, I've been playing with you.
- I didn't know.
- You know what? - No, I don't know.
- What? - S
```

sft:
```text
I don't know, I don't know.
```

### I lost my keys.

cpt:
```text
- I just told you about your old man.
- I mean he's gonna do it.
- - I don't know.
- I'm sorry.
-
```

sft:
```text
I don't know what happened.
```

### Do you want some coffee?

cpt:
```text
- Yes, I'd like to talk to you? - Yeah, I don't know.
I thought you were a good kid.
- What, fuck 
```

sft:
```text
No.
```

### I think somebody is following me.

cpt:
```text
- I want you to know you are talking about me and you don't know.
- I'll take you to the hospital.
- I'll be here.
```

sft:
```text
I don't know, I guess.
```

Content/marker metrics are teacher-forced and token-weighted. Marker accuracy includes predictable later delimiter tokens; neither metric alone measures free-generation quality. There is no pre-SFT checkpoint distinct from CPT: initialization is the CPT model.
