"""Evaluation-set builders (text + metadata only; audio is never stored in the repo).

Modules:

* :mod:`hojo_jp.eval.sets.cutetts` -- CuteTTS-jp compatible sets (v3 converter / rebuild,
  ASR-floor items, the Apache-2.0 fixed out_of_domain / phonetic sentences).
* :mod:`hojo_jp.eval.sets.hojo_cat` -- the hand-written per-category set (CC0-1.0).
* :mod:`hojo_jp.eval.sets.jvs` / :mod:`hojo_jp.eval.sets.degrade` -- unseen-speaker
  reference clips (JVS) and deterministic degradation.
* :mod:`hojo_jp.eval.sets.jsut` -- JSUT basic5000 with the jsut-label hand-checked kana.
"""
