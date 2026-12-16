"""Stop-Aware GROW RL for the Japanese Hojo-TTS-Light V2 (Phase 5, EXP-030/031).

Entry point: ``python -m hojo_jp.rl --config configs/rl/j1_grow.yaml``.
See ``docs/training/rl.md``.

* :mod:`hojo_jp.rl.data`     -- prompts (text + reference) from the merged training data
* :mod:`hojo_jp.rl.rollout`  -- G candidates per prompt with the current weights (closed-loop AR)
* :mod:`hojo_jp.rl.asr`      -- reward ASR (not the evaluation's)
* :mod:`hojo_jp.rl.rewards`  -- CER / SIM / end-of-sentence rewards, group advantages
* :mod:`hojo_jp.rl.forward`  -- teacher-forced FM velocities and stop logits of the candidates
* :mod:`hojo_jp.rl.loss`     -- ``StopAwareGrowLoss`` (LossModule for hojo_jp.train.Trainer)
* :mod:`hojo_jp.rl.model`    -- policy / reference from the J1 checkpoint
"""
