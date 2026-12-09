"""Dataset builds: one module per source, each staging a version for ``segdata promote``.

``mermaid`` and ``coralnet`` (a package) build from their own sources. ``coralscapes_v2`` and
``ucsd_mosaics`` describe a Hugging Face dataset each; ``hf_dense.py`` is their shared reading, which
the ``hf_dense_pool_ingest`` pipelines stage.
``pacific_labeled_corals`` and ``benthos_yuval`` hold the prepare nodes of their pool ingest
pipelines, which read the prefix ``<name>_raw_ingest`` published; ``external.py`` is the shared helper
of the four external pool ingests.
"""
