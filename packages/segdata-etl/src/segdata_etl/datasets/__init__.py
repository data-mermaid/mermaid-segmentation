"""Dataset builds: one module per source, each staging a version for ``segdata publish``.

``mermaid``, ``coralnet`` (a package), ``coralscapes_v2`` and ``ucsd_mosaics`` build from their own
sources; ``hf_dense.py`` is the shared dense Hugging Face build of the last two. ``catlin_seaview``, ``moorea_labeled_corals``, ``pacific_labeled_corals`` and
``benthos_yuval`` build from the prefix ``segdata ingest`` published; ``external.py`` is their
shared helper.
"""
