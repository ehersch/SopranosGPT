# LoopedMoE project extraction

The five-domain routing research has been extracted into the standalone sibling
project [ehersch/LoopedMoE](https://github.com/ehersch/LoopedMoE) (private),
located at `../LoopedMoE`, with package `looped_moe`. Future attention/expert recurrence
experiments belong there. It has its own project metadata, tests, configs, cloud
launcher and preserved bounded-run results.

The existing `moe_model/` implementation, historical configs and results remain
here for compatibility with SopranosGPT's MoE selection and previous runs. No
existing checkpoints or downloaded corpora were moved or deleted. This repository
continues to support its current dense, CPT, SFT and legacy MoE workflows.

The standalone project initially shares the existing Modal Volume and secret
names so historical checkpoint evaluation remains possible. Its app and W&B
project names are distinct. No new training is started by the extraction.
