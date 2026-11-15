"""Gene-program correlation.

Coupling between target genes and linear gene programs (weighted sums of
size-factor-normalised expression), estimated from memento's noise-corrected
moments pooled within groups, with a bootstrap over replicates (for example
donors), over cells within each group, or both.

For a condition (one level of ``condition_col``) with groups g, cells c, counts
x, size factors sf, capture rate q, program weights w and y = x / sf:

    S_c = sum_j w_j y_cj                       program score
    cov(S, t) = sum_g [sum_c S_c y_ct - (sum_c S_c)(sum_c y_ct) / n_g] / N
    var(t)    = the same form with y_ct^2 - (1 - q) x_ct / sf_c^2
    var(S)    = the same form with S_c^2 - (1 - q) sum_j w_j^2 x_cj / sf_c^2

so both variances carry memento's hypergeometric noise correction and group
means (donor, batch) never enter. The coefficient is

    cov(S, t) / (sd(t) * sd(S))        scale=None: a correlation
    cov(S, t) / (sd(t) * scale)        scale given: sd(S) replaced by a fixed
                                       reference, so a silent program gives ~0

Only the NumPy kernel is imported with the package; the CUDA kernel imports
PyTorch on first use.
"""
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import erfc

_CPU_BUDGET = 2 * 1024**3


# ------------------------------------------------------------------ inputs

def _program_matrix(programs, var_names):
    """genes x programs CSC weights aligned to ``var_names``, and program names."""
    if isinstance(programs, dict):
        programs = pd.DataFrame({k: pd.Series(v, dtype=float) for k, v in programs.items()}).fillna(0.0)
    if not isinstance(programs, pd.DataFrame):
        raise TypeError('programs must be a genes x programs DataFrame or a dict of gene weights')
    if not programs.columns.is_unique or not programs.index.is_unique:
        raise ValueError('Program names and program genes must be unique')
    values = programs.values.astype(float)
    if not np.isfinite(values).all():
        raise ValueError('Program weights must be finite')
    used = programs.index[(values != 0).any(1)]
    missing = used.difference(var_names)
    if len(missing):
        raise ValueError(f'{len(missing)} program genes are not in adata.var: {list(missing[:5])}')
    if ((values != 0).sum(0) == 0).any():
        raise ValueError('Every program needs at least one nonzero weight')
    position = pd.Series(np.arange(len(var_names)), index=var_names)
    rows, cols = np.nonzero(values)
    weights = sparse.csc_matrix((values[rows, cols], (position[programs.index[rows]].values, cols)),
                                shape=(len(var_names), programs.shape[1]))
    return weights, list(programs.columns)


def _group_table(adata, condition_col, replicate_col):
    u = adata.uns['memento']
    labels = list(u['label_columns'])
    for name, col in (('condition_col', condition_col), ('replicate_col', replicate_col)):
        if col is not None and col not in labels:
            raise ValueError(f'{name} must be one of the create_groups label columns {labels}')
    rows = [g.split(u['label_delimiter'])[1:] for g in u['groups']]
    table = pd.DataFrame(rows, index=u['groups'], columns=labels)
    out = pd.DataFrame({'condition': table[condition_col].values}, index=table.index)
    out['replicate'] = table[replicate_col].values if replicate_col is not None else table.index
    return out


def _references(references, conditions, targets, var_names):
    if references is None:
        return {c: [] for c in conditions}
    if not isinstance(references, dict):
        references = {c: list(references) for c in conditions}
    out = {}
    for c in conditions:
        refs = list(references.get(c, []))
        if len(set(refs)) != len(refs) or set(refs) & set(targets):
            raise ValueError('Reference genes must be unique and must not include a target')
        missing = [g for g in refs if g not in var_names]
        if missing:
            raise ValueError(f'Reference genes not in adata.var: {missing[:5]}')
        out[c] = refs
    return out


# ------------------------------------------------------------------ per group

def _prepare(x, sf, q, weights, weights_sq, columns):
    """Group-centred scores and targets, and their noise-corrected squares.

    Centring on the observed group means leaves every weighted statistic
    unchanged and keeps the float32 CUDA sums free of cancellation.
    """
    inverse = 1 / sf
    y = sparse.diags(inverse) @ x
    noise = (1 - q) * (sparse.diags(inverse ** 2) @ x)
    s = np.asarray((y @ weights).todense(), dtype=np.float64)
    t = np.asarray(y[:, columns].todense(), dtype=np.float64)
    s -= s.mean(0)
    t -= t.mean(0)
    s2 = s * s - np.asarray((noise @ weights_sq).todense())
    t2 = t * t - np.asarray(noise[:, columns].todense())
    return s, s2, t, t2


class _NumpyKernel:
    name = 'cpu'

    def __init__(self, budget=None):
        self.budget = _CPU_BUDGET if budget is None else budget
        self.element = 8

    def zeros(self, *shape):
        return np.zeros(shape)

    def load(self, arrays):
        return arrays

    def generator(self, seed):
        return np.random.default_rng(seed)

    def cell_weights(self, n, multiplicity, generator):
        return generator.multinomial(multiplicity * n, np.full(n, 1 / n)).astype(np.float64)

    def as_matrix(self, x):
        return np.asarray(x, dtype=np.float64)

    def weighted(self, w, prepared):
        s, s2, t, t2 = prepared
        cross = np.matmul(w[:, None, :] * t.T[None], s).transpose(0, 2, 1)
        return w.sum(1), w @ s, w @ s2, w @ t, w @ t2, cross

    def observed(self, prepared):
        s, s2, t, t2 = prepared
        return s.T @ t, s2.sum(0), t2.sum(0)

    def finalize(self, total, cov, var_s, var_t, scale, member, n_main, ref):
        with np.errstate(invalid='ignore', divide='ignore'):
            cov, var_s, var_t = cov / total[:, None, None], var_s / total[:, None], var_t / total[:, None]
            sd_t = np.sqrt(np.where(var_t > 0, var_t, np.nan))
            sd_s = np.sqrt(np.where(var_s > 0, var_s, np.nan)) if scale is None else scale[None, :]
            coef = cov / (sd_s[:, :, None] * sd_t[:, None, :])
        coef[:, member] = np.nan
        main = coef[:, :, :n_main]
        if not len(ref):
            return main, None
        background = _nanmean_last(coef[:, :, ref])
        return main, main - background[:, :, None]


def _nanmean_last(x):
    finite = np.isfinite(x)
    count = finite.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(finite, x, 0).sum(-1) / np.where(count > 0, count, np.nan)


class _TorchKernel:
    name = 'gpu'

    def __init__(self, device, budget):
        import torch
        self.torch, self.device, self.budget, self.element = torch, torch.device(device), budget, 4

    def zeros(self, *shape):
        return self.torch.zeros(shape, device=self.device, dtype=self.torch.float32)

    def load(self, arrays):
        return tuple(self.torch.as_tensor(a, device=self.device, dtype=self.torch.float32) for a in arrays)

    def generator(self, seed):
        gen = self.torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        return gen

    def cell_weights(self, n, multiplicity, generator):
        """Rows of multinomial(multiplicity * n, uniform) counts."""
        torch = self.torch
        m = torch.as_tensor(multiplicity, device=self.device)
        draws = int(m.max()) * n
        weights = torch.zeros((len(m), n), device=self.device, dtype=torch.float32)
        if draws == 0:
            return weights
        indices = torch.randint(n, (len(m), draws), device=self.device, generator=generator)
        keep = (torch.arange(draws, device=self.device)[None, :] < (m * n)[:, None]).float()
        return weights.scatter_add_(1, indices, keep)

    def as_matrix(self, x):
        return self.torch.as_tensor(np.asarray(x), device=self.device, dtype=self.torch.float32)

    def weighted(self, w, prepared):
        s, s2, t, t2 = prepared
        cross = self.torch.matmul(w[:, None, :] * t.T[None], s).transpose(1, 2)
        return w.sum(1), w @ s, w @ s2, w @ t, w @ t2, cross

    def observed(self, prepared):
        s, s2, t, t2 = prepared
        return s.T @ t, s2.sum(0), t2.sum(0)

    def finalize(self, total, cov, var_s, var_t, scale, member, n_main, ref):
        torch = self.torch
        nan = torch.nan
        cov, var_s, var_t = (v.double() for v in (cov, var_s, var_t))
        total = total.double()
        cov, var_s, var_t = cov / total[:, None, None], var_s / total[:, None], var_t / total[:, None]
        sd_t = torch.where(var_t > 0, var_t, nan).sqrt()
        if scale is None:
            sd_s = torch.where(var_s > 0, var_s, nan).sqrt()
        else:
            sd_s = torch.as_tensor(scale, device=self.device, dtype=torch.float64)[None, :]
        coef = cov / (sd_s[:, :, None] * sd_t[:, None, :])
        coef[:, torch.as_tensor(member, device=self.device)] = nan
        main = coef[:, :, :n_main]
        if not len(ref):
            return main.cpu().numpy(), None
        background = coef[:, :, torch.as_tensor(ref, device=self.device)].nanmean(-1)
        return main.cpu().numpy(), (main - background[:, :, None]).cpu().numpy()


# ------------------------------------------------------------------ bootstrap

def _replicate_draws(n_replicates, num_boot, rng):
    """(1 + num_boot) x replicates multiplicities; row 0 is the observed sample."""
    draws = rng.multinomial(n_replicates, np.full(n_replicates, 1 / n_replicates), size=num_boot)
    return np.vstack([np.ones(n_replicates, dtype=np.int64), draws])


def _condition_draws(kernel, groups, multiplicity, seeds, resample_cells, scale, weights, weights_sq,
                     columns, member, n_main, ref):
    """Coefficient and excess draws, each (1 + num_boot) x programs x targets.

    ``groups`` yields (x, sf, q, replicate index, seed index). Programs are
    processed in batches sized to the memory budget; every batch regenerates
    the same cell resampling from the group's own seed.
    """
    rows, n_targets, n_programs = multiplicity.shape[0], len(columns), weights.shape[1]
    budget = kernel.budget // kernel.element
    # without cell resampling the sums are kept per replicate and combined once
    held = rows if resample_cells else rows + multiplicity.shape[1] // 2
    batch = int(max(1, min(n_programs, (budget // 2) // (2 * held * n_targets))))
    main, excess = [], []
    for start in range(0, n_programs, batch):
        stop = min(start + batch, n_programs)
        w, w2 = weights[:, start:stop], weights_sq[:, start:stop]
        first = rows if resample_cells else multiplicity.shape[1]
        cov = kernel.zeros(first, stop - start, n_targets)
        var_s = kernel.zeros(first, stop - start)
        var_t, total = kernel.zeros(first, n_targets), kernel.zeros(first)
        for x, sf, q, replicate, seed in groups:
            n = x.shape[0]
            prepared = kernel.load(_prepare(x, sf, q, w, w2, columns))
            c0, s0, t0 = kernel.observed(prepared)
            m = multiplicity[:, replicate]
            if not resample_cells:
                cov[replicate] += c0
                var_s[replicate] += s0
                var_t[replicate] += t0
                total[replicate] += n
                continue
            cov[0] += c0
            var_s[0] += s0
            var_t[0] += t0
            total[0] += n
            generator = kernel.generator(seeds[seed])
            chunk = int(max(1, (budget // 4) // (n_targets * (n + stop - start))))
            for lo in range(1, rows, chunk):
                hi = min(lo + chunk, rows)
                cw = kernel.cell_weights(n, m[lo:hi], generator)
                nb, ss, ss2, st, st2, cross = kernel.weighted(cw, prepared)
                inverse = 1 / nb.clip(1)
                cov[lo:hi] += cross - ss[:, :, None] * st[:, None, :] * inverse[:, None, None]
                var_s[lo:hi] += ss2 - ss * ss * inverse[:, None]
                var_t[lo:hi] += st2 - st * st * inverse[:, None]
                total[lo:hi] += nb
        if not resample_cells:
            mv = kernel.as_matrix(multiplicity)
            cov = (mv @ cov.reshape(first, -1)).reshape(rows, stop - start, n_targets)
            var_s, var_t, total = mv @ var_s, mv @ var_t, mv @ total
        a, b = kernel.finalize(total, cov, var_s, var_t, None if scale is None else scale[start:stop],
                               member[start:stop], n_main, ref)
        main.append(a)
        excess.append(b)
    return np.concatenate(main, 1), (None if excess[0] is None else np.concatenate(excess, 1))


def _summary(draws):
    """Observed value, bootstrap SE, percentile interval and memento's normal p-value."""
    observed, boot = draws[0], draws[1:]
    finite = np.isfinite(boot)
    count = finite.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(finite, boot, 0).sum(0) / count
        se = np.sqrt(np.where(finite, (boot - mean) ** 2, 0).sum(0) / count)
        location = mean - observed
        stat = np.abs(observed)
        p = .5 * erfc((stat - location) / (se * 2 ** .5)) + .5 * erfc((stat + location) / (se * 2 ** .5))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)     # all-NaN columns stay NaN
            lo, hi = np.nanquantile(np.where(finite, boot, np.nan), [.025, .975], axis=0)
    bad = (count < 2) | ~(se > 0) | ~np.isfinite(observed)
    for value in (se, p, lo, hi):
        value[bad] = np.nan
    return observed, se, lo, hi, p, count


def _frame(kind, condition, statistic, draws, programs, targets):
    observed, se, lo, hi, p, count = _summary(draws)
    index = pd.MultiIndex.from_product([programs, targets], names=['program', 'target'])
    out = pd.DataFrame({'coef': observed.ravel(), 'se': se.ravel(), 'ci_lo': lo.ravel(), 'ci_hi': hi.ravel(),
                        'pval': p.ravel(), 'n_draws': count.ravel()}, index=index).reset_index()
    out.insert(0, 'statistic', statistic)
    out.insert(0, 'condition', condition)
    out.insert(0, 'kind', kind)
    return out


def ht_program_correlation(
    adata,
    programs,
    targets,
    condition_col,
    replicate_col=None,
    contrast=None,
    references=None,
    scale=None,
    num_boot=2000,
    resample_cells=None,
    random_state=5,
    backend='cpu',
    gpu_device='cuda',
    gpu_memory_budget=None,
    return_draws=False,
):
    """Estimate and compare the coupling of target genes to gene programs.

    Run ``setup_memento`` and ``create_groups`` first. Cells are pooled within
    the groups of each ``condition_col`` level, so the remaining label columns
    (replicate, batch, subtype) are absorbed as group means.

    Parameters
    ----------
    programs : DataFrame (genes x programs) or dict program -> {gene: weight}
        Linear weights on size-factor-normalised expression; zero means the
        gene is not a member. A target with a nonzero weight in a program gets
        NaN for that program (it would correlate with itself).
    targets : list of gene names.
    condition_col : label column whose levels are estimated separately.
    replicate_col : label column that is the resampling unit (for example the
        donor). A replicate drawn k times enters every condition it belongs to
        k times, so replicates shared between conditions stay paired. None
        resamples cells only.
    contrast : (a, b) or a list of pairs; reports level a minus level b.
    references : list, or dict condition level -> list, of background genes.
        Adds the statistic ``excess``: the target's coefficient minus the mean
        coefficient of the references in the same condition and draw.
    scale : per-program reference SD of the score (array or Series aligned to
        the programs). None reports a correlation.
    resample_cells : resample cells within each group. None (default) does so
        only when there is no ``replicate_col``. With replicates, False
        resamples replicates alone from group sufficient statistics: the
        between-replicate spread already contains the cell sampling noise, and
        adding a cell layer on top counts it twice (in null comparisons of
        donor halves the two-level standard errors were about 1.5 times too
        large). True is kept for designs where that is wanted.
    backend : 'cpu' (NumPy) or 'gpu' (CUDA; float32 sums, float64 ratios).
    gpu_memory_budget : working memory in MB; None adapts to free memory.

    Returns
    -------
    DataFrame with one row per kind ('estimate' or 'contrast'), condition,
    statistic ('coef' or 'excess'), program and target: the observed value,
    bootstrap SE, 95% percentile interval, normal-approximation p-value against
    zero and the number of finite draws. ``return_draws=True`` also returns a
    dict (condition, statistic) -> array (1 + num_boot) x programs x targets
    whose row 0 is the observed value.
    """
    if backend not in ('cpu', 'gpu'):
        raise ValueError('backend must be cpu or gpu')
    if resample_cells is None:
        resample_cells = replicate_col is None
    if not isinstance(resample_cells, (bool, np.bool_)):
        raise ValueError('resample_cells must be boolean or None')
    if replicate_col is None and not resample_cells:
        raise ValueError('Nothing to resample: give replicate_col or set resample_cells=True')
    if isinstance(num_boot, (bool, np.bool_)) or int(num_boot) != num_boot or num_boot < 2:
        raise ValueError('num_boot must be an integer >= 2')
    num_boot = int(num_boot)
    u = adata.uns['memento']
    if u['estimator_type'] != 'hyper_relative':
        raise NotImplementedError("Program correlation supports estimator_type='hyper_relative' only")
    var_names = adata.var.index
    targets = list(targets)
    if not targets or len(set(targets)) != len(targets) or not set(targets).issubset(var_names):
        raise ValueError('targets must be unique gene names present in adata.var')
    weights, names = _program_matrix(programs, var_names)
    weights_sq = weights.multiply(weights).tocsc()
    if scale is not None:
        scale = (scale.reindex(names).values if isinstance(scale, pd.Series) else np.asarray(scale)).astype(float)
        if scale.shape != (len(names),) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('scale must give one finite positive value per program')
    table = _group_table(adata, condition_col, replicate_col)
    conditions = list(dict.fromkeys(table.condition))
    pairs = [] if contrast is None else ([tuple(contrast)] if isinstance(contrast[0], str) else [tuple(c) for c in contrast])
    for a, b in pairs:
        if a not in conditions or b not in conditions or a == b:
            raise ValueError(f'contrast levels must be two different levels of {condition_col}: {conditions}')
    used = conditions if not pairs else list(dict.fromkeys(level for pair in pairs for level in pair))
    refs = _references(references, used, targets, var_names)
    position = pd.Series(np.arange(len(var_names)), index=var_names)

    if backend == 'gpu':
        try:
            import torch
        except ImportError as exc:
            raise ImportError('GPU execution requires PyTorch; install memento-de[gpu] with a CUDA-enabled torch build') from exc
        device = torch.device(gpu_device)
        if device.type != 'cuda':
            raise ValueError('gpu_device must be a CUDA device')
        if not torch.cuda.is_available():
            raise RuntimeError('GPU execution requires an available CUDA device and a CUDA-enabled PyTorch build')
        with torch.cuda.device(device):
            free, _ = torch.cuda.mem_get_info()
        budget = min(int(free * .5), 8 * 1024**3) if gpu_memory_budget is None else min(int(gpu_memory_budget) * 1024**2, int(free * .75))
        kernel = _TorchKernel(device, budget)
    else:
        kernel = _NumpyKernel()
    return _run(adata, kernel, table, used, pairs, refs, targets, position, weights, weights_sq, names, scale,
                num_boot, resample_cells, replicate_col is not None, random_state, return_draws)


def _run(adata, kernel, table, used, pairs, refs, targets, position, weights, weights_sq, names, scale,
         num_boot, resample_cells, resample_replicates, random_state, return_draws):
    u = adata.uns['memento']
    seeds = np.random.SeedSequence(random_state).spawn(len(table) + 1)
    replicates = list(dict.fromkeys(table.replicate[table.condition.isin(used)]))
    replicate_index = {r: i for i, r in enumerate(replicates)}
    if resample_replicates:
        multiplicity = _replicate_draws(len(replicates), num_boot, np.random.default_rng(seeds[-1]))
    else:
        multiplicity = np.ones((num_boot + 1, len(replicates)), dtype=np.int64)
    seed_values = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in seeds[:-1]]
    size_factor = adata.obs['memento_size_factor'].values
    membership = adata.obs['memento_group'].values
    draws = {}

    def compute():
        for condition in used:
            members = table.index[table.condition == condition]
            groups = []
            for group in members:
                x = u['group_cells'][group]
                sf = np.asarray(size_factor[membership == group], dtype=np.float64)
                q = float(u['group_q'][group])
                if sf.shape != (x.shape[0],) or not np.isfinite(sf).all() or np.any(sf <= 0):
                    raise ValueError('Size factors must be finite, positive and match the group cells')
                if not 0 <= q < 1:
                    raise ValueError('Capture rates must lie in [0, 1)')
                groups.append((x, sf, q, replicate_index[table.replicate[group]], table.index.get_loc(group)))
            genes = targets + refs[condition]
            columns = position[genes].values
            member = np.asarray(weights[columns].T.toarray() != 0)
            ref = np.arange(len(targets), len(genes))
            main, excess = _condition_draws(kernel, groups, multiplicity, seed_values, resample_cells, scale,
                                            weights, weights_sq, columns, member, len(targets), ref)
            draws[(condition, 'coef')] = main
            if excess is not None:
                draws[(condition, 'excess')] = excess

    if kernel.name == 'gpu':
        torch = kernel.torch
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.no_grad():
                compute()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
    else:
        compute()

    frames = [_frame('estimate', c, s, d, names, targets) for (c, s), d in draws.items()]
    for a, b in pairs:
        for statistic in ('coef', 'excess'):
            if (a, statistic) in draws and (b, statistic) in draws:
                difference = draws[(a, statistic)] - draws[(b, statistic)]
                frames.append(_frame('contrast', f'{a} - {b}', statistic, difference, names, targets))
                if return_draws:
                    draws[(f'{a} - {b}', statistic)] = difference
    result = pd.concat(frames, ignore_index=True)
    result.attrs['memento'] = {
        'backend': kernel.name, 'num_boot': num_boot, 'resample_cells': bool(resample_cells),
        'resample_replicates': bool(resample_replicates), 'n_replicates': len(replicates),
        'scaled': scale is not None, 'pooling': 'within_group', 'approx': 'norm'}
    return (result, draws) if return_draws else result
