"""
Prompt pieces for the router's state encoding.

The final prompt is NOT built from a template of our own: it is the dataset's own
`instruction` field (RePO wording, kept verbatim) with its embedded
`<SMILES> ... </SMILES>` span swapped for the current molecule, followed by
`CONTEXT_SUFFIX` carrying the drug-likeness / objective-score context. See
`morse.router.state.build_state`, which does that assembly.

Note on what is deliberately absent: there is no "Step: n/max" line and no
"answer with [Action] [/Action]" instruction in `CONTEXT_SUFFIX`. Qwen never
generates the action here — it only turns this text into an embedding, and
`RouterPolicy` picks the action from that embedding. Telling the model how to
format an answer it never produces would only add tokens. Which actions are
legal is enforced in code by `morse.router.agent.build_action_masks`, not by
the prompt.
"""

# Kept for the record / future use if the router is ever run as a generative
# chat policy. `build_state` does not prepend it (the encoder embeds the state
# text alone), so changing it does not affect current training.
SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The User provides a multi-objective "
    "molecular optimization instruction together with drug-likeness and objective-score "
    "context for the current molecule. The Assistant selects exactly one action from the "
    "given choices. Select stop only when no further modification is needed. The selected "
    "action must be enclosed within [Action] [/Action] tags, e.g. [Action]qed[/Action]."
)

# Appended to the (SMILES-substituted) instruction at EVERY step, including the first
# one — the seed molecule's drug-likeness and property context matters just as much as
# any later intermediate's.
#
# "Objective scores": only this state's own task objectives are reported (see
# state.build_state) — the action mask already restricts which properties this task can
# act on, so showing one it never touches would just be noise, especially now that
# --policy_arch no_numeric means this text is the *only* channel property values reach
# the policy through at all (the numeric feature vector still carries all four, for
# --policy_arch original's fixed NUMERIC_DIM, but no_numeric ignores it entirely).
CONTEXT_SUFFIX = (
    "\nLipinski's Rule of Five: MW={mw:.1f}, LogP={logp:.2f}, HBD={hbd}, HBA={hba}\n"
    "Objective scores: {property_scores}"
)
