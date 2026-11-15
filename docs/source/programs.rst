Gene programs
=============

``ht_program_correlation`` estimates how strongly a target gene tracks a gene
program, and tests whether that differs between two conditions (for example
two cell types). A program is a linear score: a weighted sum of
size-factor-normalised expression over its member genes.

.. code-block:: python

   memento.setup_memento(adata, q_column="q")
   memento.create_groups(adata, label_columns=["donor", "cell_type"])

   programs = pd.DataFrame(0.0, index=adata.var.index, columns=["ifn", "ecm"])
   programs.loc[ifn_genes, "ifn"] = 1 / len(ifn_genes)
   programs.loc[ecm_genes, "ecm"] = 1 / len(ecm_genes)

   result = memento.ht_program_correlation(
       adata, programs, targets=["STAT1"],
       condition_col="cell_type", replicate_col="donor",
       contrast=("fibroblast", "enterocyte"),
       num_boot=2000, backend="gpu",
   )

Only ``setup_memento`` and ``create_groups`` are required. The result is a long
table with one row per condition (or contrast), program and target: the
observed coefficient, bootstrap standard error, 95% percentile interval and a
normal-approximation p-value against zero. P-values are unadjusted.

Estimator
---------

Within one level of ``condition_col`` the covariance of the score with the
target, and both variances, are pooled over the groups of that level after
removing each group's own mean, so donor, batch or subtype offsets do not
enter. The target variance and the score variance carry the same
hypergeometric noise correction as ``compute_1d_moments``; the score's noise
is the weighted sum of its genes' noise terms. A one-gene program in a single
group reproduces the pair correlation of ``compute_2d_moments`` computed with
the same size factors.

With ``scale=None`` the coefficient is a correlation. Passing ``scale`` (one
reference standard deviation per program) replaces the score's own standard
deviation, which keeps conditions comparable when a program is silent in one
of them: the coefficient then goes to zero instead of being a ratio of two
small numbers. A target that is itself a member of a program is reported as
NaN for that program.

Matched background
------------------

``references`` names background genes, for all conditions or per condition.
The table then also carries the statistic ``excess``: the target's
coefficient minus the mean coefficient of the references, computed in the
same condition and the same bootstrap draw. Choose references that match the
target on expression level and detection; the excess removes coupling that
any similarly expressed gene would show.

What is resampled
-----------------

* ``replicate_col`` given (default ``resample_cells=None``): replicates are
  resampled with replacement and the group sufficient statistics are re-summed.
  A replicate drawn twice enters every condition it belongs to twice, so
  replicates shared by two conditions stay paired in a contrast.
* no ``replicate_col``: cells are resampled within each group, as in the other
  memento tests. This treats cells as independent.
* ``resample_cells=True`` with ``replicate_col``: both layers. The
  between-replicate spread already includes cell sampling noise, so this counts
  it twice; in one check on real data, comparing two random halves of a population's
  donors the standard errors were about 1.5 times too large. Prefer the
  default unless the within-replicate layer is specifically wanted.

Check calibration on your own data by splitting the replicates of one
condition into two random halves and testing them against each other.

Backends
--------

``backend="gpu"`` runs the weighted sums on CUDA in float32 with TF32 disabled
and forms the ratios in float64. Programs are processed in batches sized to
``gpu_memory_budget`` (MiB; ``None`` targets half the free memory, capped at
8 GiB); every batch regenerates the same cell resampling from per-group seeds,
so the batch size does not change the draws. Replicate draws are generated on
the CPU and are identical for both backends; cell draws differ between
backends for the same seed.
