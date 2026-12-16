"""Synthesizer adapters (see :mod:`hojo_jp.eval.synth`).

Each module exposes ``create(**options)``. Heavy dependencies (torch, onnxruntime and the
upstream ``model`` / ``utils`` / ``onnx`` code) are imported inside ``create`` only.
"""
