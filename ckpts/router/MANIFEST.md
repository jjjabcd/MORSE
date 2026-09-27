# MORSE Router checkpoints

All three policies were trained with `Qwen/Qwen2.5-7B-Instruct` as a frozen state encoder.
The policy input width is 3584 and each task has four task-specific actions.

| Task | Action names | SHA256 |
|---|---|---|
| BDP | `drd2`, `plogp`, `bbbp`, `stop` | `080554d89725ff5fa45aaf10a74cfad64210e4444fb009dde6cd441feb621e2e` |
| BDQ | `qed`, `drd2`, `bbbp`, `stop` | `613182a59cec32c075fea4c25df77462ff02cdc1dff7c0b5ab7566d3bdb0006c` |
| BPQ | `qed`, `plogp`, `bbbp`, `stop` | `c47a0755480d721587a8779134186004d23b966d82ca6ea7e4cc374b80196b9a` |

These files use regular Git, not Git LFS.
