"""Backward-compatible exports; full implementations live in brains.py."""
from brains import MLPBrain as NeuralNetwork, MLPBrain, NEATGenome, NEATEvolver

__all__ = ["NeuralNetwork", "MLPBrain", "NEATGenome", "NEATEvolver"]
