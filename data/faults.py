"""Opt-in reintroduction of the pipeline faults fixed on 2026-11-07, for the controlled fault ablation.

Set ``CAMUS_FAULTS`` to a comma-separated list (or ``all``) before the training or evaluation process starts.
Unset, nothing changes: every normal run trains with the corrected pipeline. Each fault is restored exactly as it
was in commit 65e90a6^ (the last commit before the fixes):

  input_scale     A.Normalize divides the [0, 1] frames by 255 again, so inputs lie in about [-1, -0.992].
                  Also needed when *evaluating* a model trained with it.
  flip            A.HorizontalFlip(p=0.5) after the resize; on (x, y) arrays it turns images upside down.
  pivot           ProbeOriginRotation pivots at (w // 2, 0), mid-depth on the lateral edge, not the apex.
  soft_select     the best checkpoint is chosen on soft (softmax) validation Dice instead of hard Dice.
  transunet_init  TransUNet is built as before the fix (encoder='bit': BiT encoder, ViT-B/16 from augreg_in21k
                  with random position embeddings and projection). Other models ignore it.
"""
import os

KNOWN = ('input_scale', 'flip', 'pivot', 'soft_select', 'transunet_init')


def active_faults() -> frozenset:
    raw = {x.strip() for x in os.environ.get('CAMUS_FAULTS', '').split(',') if x.strip()}
    if 'all' in raw:
        raw = (raw - {'all'}) | set(KNOWN)
    unknown = raw - set(KNOWN)
    if unknown:
        raise ValueError(f'CAMUS_FAULTS has unknown entries {sorted(unknown)}; known: {", ".join(KNOWN)}')
    return frozenset(raw)
