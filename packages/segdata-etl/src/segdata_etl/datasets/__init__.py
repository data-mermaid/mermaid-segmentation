"""Dataset builds: one module per source, each staging a version for ``segdata promote``.

``mermaid``, ``coralnet`` (a package), ``coralscapes_v2`` and ``ucsd_mosaics`` build from their own
sources; ``hf_dense.py`` is the shared dense Hugging Face build of the last two.
``pacific_labeled_corals`` and ``benthos_yuval`` hold the prepare nodes of their pool ingest
pipelines, which read the prefix ``segdata ingest`` published; ``external.py`` is the shared helper
of the four external pool ingests.
"""
