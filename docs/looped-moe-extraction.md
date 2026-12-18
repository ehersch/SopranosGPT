# LoopedMoE extraction

MoE and five-domain routing experiments live in the standalone
[LoopedMoE repository](https://github.com/ehersch/LoopedMoE).

On December 18, 2026, SopranosGPT removed its legacy `moe_model/`, MoE configs,
launcher, tests and routing-specific reports. The dense training, CPT, SFT and
generation workflows remain here. MoE configs now fail with a migration message.

The removed working-tree files, including the uncommitted smoke-results edit,
are committed in [LoopedMoE under `legacy/sopranosgpt/`](https://github.com/ehersch/LoopedMoE/tree/main/legacy/sopranosgpt),
with a checksum manifest. A local archive is also retained in LoopedMoE's
`archives/` directory. Earlier committed versions also remain in this repository's
Git history. Local checkpoints and downloaded corpora were not deleted.
