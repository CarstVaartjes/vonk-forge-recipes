"""The quick probe: a few minutes of speed and behaviour lanes on a passed serving recipe.

``plan`` decides the lanes from the launch's published facts, ``runner`` runs them
within one deadline (``budget``) through one door (``client``), each lane in its own
module (``decode``, ``prefill``, ``burst``, ``tool_call``, ``media``) on the probe's own
texts (``corpus``). The result is the public ``QuickProbeResult`` contract; the sweep
holds the lane for it after the pass (``sweep_probe``) and never changes a verdict.
"""
