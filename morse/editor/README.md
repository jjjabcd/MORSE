# Property-specific Editor Networks

MORSE의 editor는 입력 분자의 구조를 가능한 한 유지하면서 하나의 목표 특성을 개선하는
분자 생성 모델입니다. Multi-objective Router는 현재 상태에서 어떤 editor를 호출할지
선택하고, 선택된 editor가 다음 후보 분자를 생성합니다.

## 공개 범위

이 저장소는 **이미 학습된 editor checkpoint와 해당 checkpoint를 사용해 분자를 생성하는
inference 코드만 제공합니다.**

제공하는 항목:

- 공유 foundation editor checkpoint
- QED, DRD2, penalized logP, BBBP용 property-specific adapter checkpoint
- checkpoint를 불러오기 위한 model runtime
- LoRA adapter 로드 코드
- SMILES tokenization 및 decoding에 필요한 inference 코드
- 명령행 및 Python generation interface

제공하지 않는 항목:

- Foundation model 훈련 코드
- Property-specific adapter 학습 및 파인튜닝 코드
- 지도학습, 강화학습 및 reward optimization 코드
- 훈련용 objective와 loss 구현
- Foundation pretraining data
- Property-specific training/validation data
- 데이터 전처리 및 학습 데이터 구축 코드
- optimizer state, 중간 checkpoint, training log

따라서 공개된 코드만으로 editor를 처음부터 다시 학습하거나 새로운 property adapter를
파인튜닝할 수는 없습니다. 공개 checkpoint를 사용한 molecular generation이 이 모듈의
지원 범위입니다.

Editor 훈련 코드 및 훈련 데이터에 관한 문의는 논문 저자에게 직접 연락해 주십시오.

## 제공 Editor

| 이름 | 목표 특성 | Adapter |
|---|---|---|
| QED | Drug-likeness | `qed_lora.pt` |
| DRD2 | DRD2 activity | `drd2_lora.pt` |
| penalized logP | Penalized octanol-water partition coefficient | `plogp_lora.pt` |
| BBBP | Blood-brain barrier permeability | `bbbp_lora.pt` |

네 adapter는 하나의 property-agnostic foundation checkpoint를 공유합니다. `benchmark=None`
또는 `benchmark="none"`을 사용하면 adapter 없이 foundation editor만 실행합니다.

## Checkpoint 구조

Editor checkpoint는 Git LFS로 관리합니다. Repository root에서 다음을 실행합니다.

```bash
git lfs install
git lfs pull --include="ckpts/editor/**"
```

Editor runtime이 기대하는 기본 구조는 다음과 같습니다.

```text
ckpts/editor/
├── foundation/
│   ├── foundation_final.pt
│   ├── configs.csv
│   └── char2idx.csv
└── adapters/
    ├── qed_lora.pt
    ├── drd2_lora.pt
    ├── plogp_lora.pt
    └── bbbp_lora.pt
```

- `foundation_final.pt`: 모든 property editor가 공유하는 foundation weight
- `configs.csv`: checkpoint를 재구성하는 model architecture 설정
- `char2idx.csv`: character-level SMILES vocabulary
- `*_lora.pt`: property별 LoRA adapter weight

## 명령행 사용

QED editor로 aspirin의 유사체를 생성하는 예시입니다.

```bash
morse-editor-optimize \
  --checkpoints ckpts/editor \
  --benchmark qed \
  --smiles "CC(=O)Oc1ccccc1C(=O)O" \
  --K 20 \
  --top 5 \
  --device cuda:0
```

지원하는 `--benchmark` 값은 다음과 같습니다.

```text
qed | drd2 | plogp | bbbp | none
```

CPU에서도 실행할 수 있습니다.

```bash
morse-editor-optimize \
  --checkpoints ckpts/editor \
  --benchmark qed \
  --smiles "CC(=O)Oc1ccccc1C(=O)O" \
  --K 20 \
  --device cpu
```

여러 분자를 생성하려면 한 줄에 하나의 SMILES가 들어 있는 파일을 전달합니다.

```bash
morse-editor-optimize \
  --checkpoints ckpts/editor \
  --benchmark plogp \
  --input sources.smi \
  --K 20 \
  --top 5 \
  --json \
  --device cuda:0
```

## Python 사용

```python
from morse.editor import COMAGPTOptimizer

editor = COMAGPTOptimizer.from_checkpoints(
    "ckpts/editor",
    benchmark="qed",
    device="cuda:0",
)

result = editor.optimize(
    "CC(=O)Oc1ccccc1C(=O)O",
    K=20,
)

print("source:", result["source"])
for candidate in result["candidates"][:5]:
    print(candidate["similarity"], candidate["smiles"])
```

반환되는 candidate에는 생성된 SMILES와 source molecule에 대한 Tanimoto similarity가
포함됩니다. Invalid SMILES와 동일 호출 안의 중복 SMILES는 반환 전에 제거됩니다.

## Candidate 생성 방식

기본값인 `num_beams=1`에서는 서로 다른 latent sample을 사용해 `K`개의 후보를 생성합니다.

```python
result = editor.optimize(smiles, K=20, num_beams=1)
```

`num_beams>1`에서는 latent 하나를 사용한 token-level beam search를 수행합니다.

```python
result = editor.optimize(smiles, num_beams=16)
```

두 옵션은 곱해지지 않습니다.

- `num_beams <= 1`: `K`개의 independently sampled latent 후보
- `num_beams > 1`: `K`를 사용하지 않고 `num_beams`개의 beam hypothesis

Generation은 stochastic할 수 있으므로 같은 입력과 checkpoint를 사용해도 호출마다 후보가
달라질 수 있습니다.

## MORSE Router에서 사용

Router는 task의 action에 해당하는 editor를 미리 로드한 뒤 각 timestep에서 하나를
선택합니다.

```python
from morse.editor import COMAGPTOptimizer

editors = {
    name: COMAGPTOptimizer.from_checkpoints(
        "ckpts/editor",
        benchmark=name,
        device="cuda:0",
    )
    for name in ("qed", "drd2", "plogp", "bbbp")
}
```

실제 Router는 선택한 task에 필요한 세 editor만 로드합니다. 예를 들어 `bdq` task는
`bbbp`, `drd2`, `qed` editor와 `stop` action을 사용합니다.

## 재현 및 사용 시 주의사항

1. 모든 adapter는 함께 배포된 foundation checkpoint와 vocabulary를 사용해야 합니다.
2. 다른 foundation weight와 adapter를 조합하면 정상 동작을 보장하지 않습니다.
3. `num_beams>1`에서는 `K`가 사용되지 않습니다.
4. 생성 모델의 출력은 stochastic하며 논문 결과와 개별 SMILES가 정확히 일치하지 않을 수
   있습니다.
5. 이 모듈은 checkpoint inference를 위한 공개 범위이며 training 및 finetuning은 지원하지
   않습니다.

## 라이선스

Source code에는 repository의 `LICENSE`가 적용됩니다. Editor checkpoint 다운로드 방법은
repository의 `ckpts/editor/README.md`를 확인하십시오. Editor 학습 코드와 학습 데이터에
관한 정보가 필요한 경우 저장소 저자에게 직접 문의해 주십시오.
