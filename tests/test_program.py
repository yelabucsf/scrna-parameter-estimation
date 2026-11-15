"""Program correlation: estimator, two-level bootstrap and backend agreement."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import anndata as ad
import memento
from memento import program

Q = .07


@pytest.fixture
def data():
    """6 donors x 2 conditions x 2 subtypes; every gene is overdispersed and a latent
    factor couples g0-g4, strongly in condition a and weakly in b."""
    rng = np.random.default_rng(3)
    rows, obs = [], []
    for donor in range(6):
        for condition in 'ab':
            for subtype in 'xy':
                n = 100 + 10 * donor
                latent = rng.gamma(2, .5, n)[:, None]
                rate = 3 * rng.uniform(.5, 2, 12) * (1 + donor / 4) * rng.gamma(4, .25, (n, 12))
                rate[:, :5] *= latent if condition == 'a' else latent ** .2
                rows.append(rng.poisson(rate * rng.uniform(.6, 1.6, n)[:, None]))
                obs += [(f'd{donor}', condition, subtype)] * n
    a = ad.AnnData(sparse.csr_matrix(np.vstack(rows).astype(float)),
                   obs=pd.DataFrame(obs, columns=['donor', 'condition', 'subtype']),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(12)]))
    a.obs.index = [f'c{i}' for i in range(a.n_obs)]
    a.obs['q'] = Q
    memento.setup_memento(a, q_column='q', filter_mean_thresh=0, trim_percent=.5, shrinkage=0)
    memento.create_groups(a, label_columns=['donor', 'condition', 'subtype'])
    progs = pd.DataFrame(0., index=a.var.index, columns=['p_lat', 'p_mix', 'p_one'])
    progs.loc[['g1', 'g2', 'g3'], 'p_lat'] = [.5, 1., 2.]
    progs.loc[['g6', 'g7', 'g2'], 'p_mix'] = [1., -1., .5]
    progs.loc['g4', 'p_one'] = 1.
    return a, progs


def pooled(a, progs, targets, condition, multiplicity=None, weights=None):
    """Direct, uncentred reference: (cov, var_s, var_t) pooled within groups."""
    u = a.uns['memento']
    w = progs.values
    cols = [a.var.index.get_loc(t) for t in targets]
    cov = np.zeros((w.shape[1], len(cols))); vs = np.zeros(w.shape[1]); vt = np.zeros(len(cols)); total = 0.
    for group in u['groups']:
        donor, cond, _ = group.split('^')[1:]
        if cond != condition:
            continue
        x = u['group_cells'][group].toarray()
        sf = a.obs['memento_size_factor'].values[(a.obs['memento_group'] == group).values]
        cw = np.ones(len(x)) if weights is None else weights[group]
        cw = cw * (1 if multiplicity is None else multiplicity[donor])
        if cw.sum() == 0:
            continue
        y = x / sf[:, None]
        noise = (1 - Q) * x / (sf ** 2)[:, None]
        s, t = y @ w, y[:, cols]
        n = cw.sum()
        cov += (s * cw[:, None]).T @ t - np.outer(cw @ s, cw @ t) / n
        vs += cw @ (s * s - noise @ (w * w)) - (cw @ s) ** 2 / n
        vt += cw @ (t * t - noise[:, cols]) - (cw @ t) ** 2 / n
        total += n
    return cov / total, vs / total, vt / total


def coefficient(cov, vs, vt, scale=None):
    return cov / (np.sqrt(vt)[None, :] * (np.sqrt(vs) if scale is None else np.asarray(scale))[:, None])


def estimates(result, condition, statistic='coef'):
    r = result[(result.kind == 'estimate') & (result.condition == condition) & (result.statistic == statistic)]
    return r.pivot(index='program', columns='target', values='coef')


def test_observed_matches_direct_formula_and_memento_pair_moments(data):
    a, progs = data
    targets = ['g0', 'g9']
    r = memento.ht_program_correlation(a, progs, targets, 'condition', 'donor', num_boot=10, resample_cells=False)
    for condition in 'ab':
        ref = coefficient(*pooled(a, progs, targets, condition))
        np.testing.assert_allclose(estimates(r, condition).loc[progs.columns, targets], ref, rtol=1e-10)
    assert estimates(r, 'a').loc['p_lat', 'g0'] > estimates(r, 'b').loc['p_lat', 'g0'] + .2
    # one group, one-gene program: memento's own corrected moments with the same size factors
    from memento.estimator import _hyper_1d_relative, _hyper_cov_relative
    group = a.uns['memento']['groups'][0]
    keep = (a.obs['memento_group'] == group).values
    b = a[keep].copy()
    b.uns['memento'] = dict(a.uns['memento'], groups=[group])
    one = memento.ht_program_correlation(b, progs[['p_one']], ['g0'], 'condition', num_boot=5)
    x, sf = a.uns['memento']['group_cells'][group], a.obs['memento_size_factor'].values[keep]
    cov = _hyper_cov_relative(x, x.shape[0], sf, Q, idx1=np.array([4]), idx2=np.array([0]))
    _, var = _hyper_1d_relative(x, x.shape[0], Q, sf)
    np.testing.assert_allclose(one.coef.iloc[0], cov[0] / np.sqrt(var[4] * var[0]), rtol=1e-10)


def test_scale_members_and_references(data):
    a, progs = data
    scale = pd.Series([2., 3., 5.], index=progs.columns)
    refs = {'a': ['g8', 'g9', 'g10'], 'b': ['g9', 'g11']}
    r = memento.ht_program_correlation(a, progs, ['g0', 'g2'], 'condition', 'donor', references=refs,
                                       scale=scale, num_boot=10, resample_cells=False)
    for condition in 'ab':
        genes = ['g0', 'g2'] + refs[condition]
        ref = coefficient(*pooled(a, progs, genes, condition), scale=scale.values)
        got = estimates(r, condition).loc[progs.columns, ['g0', 'g2']].values
        np.testing.assert_allclose(got[:, 0], ref[:, 0], rtol=1e-10)
        assert np.isnan(got[:2, 1]).all() and np.isfinite(got[2, 1])        # g2 is in p_lat and p_mix
        excess = estimates(r, condition, 'excess').loc[progs.columns, 'g0'].values
        np.testing.assert_allclose(excess, ref[:, 0] - ref[:, 2:].mean(1), rtol=1e-9)


def test_replicate_bootstrap_matches_recomputation_and_pairs_shared_replicates(data, monkeypatch):
    a, progs = data
    rng = np.random.default_rng(0)
    fixed = np.vstack([np.ones(6, dtype=int), rng.multinomial(6, np.full(6, 1 / 6), size=7)])
    fixed[3] = [0, 0, 0, 0, 0, 6]
    monkeypatch.setattr(program, '_replicate_draws', lambda *args: fixed)
    r, draws = memento.ht_program_correlation(a, progs, ['g0'], 'condition', 'donor', contrast=('a', 'b'),
                                              num_boot=7, resample_cells=False, return_draws=True)
    for b in range(8):
        mult = {f'd{d}': fixed[b, d] for d in range(6)}
        for condition in 'ab':
            ref = coefficient(*pooled(a, progs, ['g0'], condition, multiplicity=mult))
            np.testing.assert_allclose(draws[(condition, 'coef')][b], ref, rtol=1e-9)
    np.testing.assert_allclose(draws[('a - b', 'coef')], draws[('a', 'coef')] - draws[('b', 'coef')])
    c = r[(r.kind == 'contrast') & (r.statistic == 'coef')].set_index('program')
    np.testing.assert_allclose(c.se, np.std(draws[('a - b', 'coef')][1:, :, 0], axis=0))
    assert ((c.pval >= 0) & (c.pval <= 1)).all() and (c.n_draws == 7).all()
    # the same cells under two condition labels: a paired replicate bootstrap cancels exactly
    twin = ad.concat([a[a.obs.condition == 'a'], a[a.obs.condition == 'a']])
    twin.obs['condition'] = ['a'] * (twin.n_obs // 2) + ['b'] * (twin.n_obs // 2)
    twin.obs.index = [f'c{i}' for i in range(twin.n_obs)]
    twin.uns['memento'] = {k: v for k, v in a.uns['memento'].items()}
    twin.obs['memento_size_factor'] = np.tile(a.obs['memento_size_factor'].values[(a.obs.condition == 'a').values], 2)
    memento.create_groups(twin, label_columns=['donor', 'condition', 'subtype'])
    monkeypatch.undo()
    _, d = memento.ht_program_correlation(twin, progs, ['g0'], 'condition', 'donor', contrast=('a', 'b'),
                                          num_boot=50, resample_cells=False, return_draws=True)
    np.testing.assert_allclose(d[('a - b', 'coef')], 0, atol=1e-12)
    assert np.std(d[('a', 'coef')][1:], axis=0).min() > 0


def test_cell_bootstrap_matches_recorded_weights_and_is_reproducible(data, monkeypatch):
    a, progs = data
    recorded = []
    original = program._NumpyKernel.cell_weights

    def record(self, n, multiplicity, generator):
        w = original(self, n, multiplicity, generator)
        np.testing.assert_array_equal(w.sum(1), np.asarray(multiplicity) * n)
        recorded.append(w)
        return w

    monkeypatch.setattr(program._NumpyKernel, 'cell_weights', record)
    kwargs = dict(contrast=('a', 'b'), num_boot=6, random_state=11, return_draws=True, resample_cells=True)
    r, draws = memento.ht_program_correlation(a, progs, ['g0', 'g9'], 'condition', 'donor', **kwargs)
    groups = [g for c in 'ab' for g in a.uns['memento']['groups'] if g.split('^')[2] == c]
    assert len(recorded) == len(groups)
    for b in range(1, 7):
        weights = {g: w[b - 1] for g, w in zip(groups, recorded)}
        for condition in 'ab':
            ref = coefficient(*pooled(a, progs, ['g0', 'g9'], condition, weights=weights))
            np.testing.assert_allclose(draws[(condition, 'coef')][b], ref, rtol=1e-8)
    again = memento.ht_program_correlation(a, progs, ['g0', 'g9'], 'condition', 'donor', **kwargs)[0]
    pd.testing.assert_frame_equal(r, again)
    cells_only = memento.ht_program_correlation(a, progs, ['g0'], 'condition', num_boot=200, random_state=1)
    both = memento.ht_program_correlation(a, progs, ['g0'], 'condition', 'donor', num_boot=200, random_state=1,
                                          resample_cells=True)
    donors = memento.ht_program_correlation(a, progs, ['g0'], 'condition', 'donor', num_boot=200, random_state=1)
    assert np.isfinite(cells_only.se).all() and (cells_only.se > 0).all()
    assert both.se.mean() > cells_only.se.mean() and both.se.mean() > donors.se.mean()
    assert cells_only.attrs['memento']['resample_cells'] and not donors.attrs['memento']['resample_cells']


def test_program_batches_do_not_change_the_draws(data, monkeypatch):
    a, progs = data
    kwargs = dict(references=['g9', 'g10'], contrast=('a', 'b'), num_boot=12, random_state=4, resample_cells=True)
    full = memento.ht_program_correlation(a, progs, ['g0'], 'condition', 'donor', **kwargs)
    monkeypatch.setattr(program, '_CPU_BUDGET', 64)                # forces one program per batch
    small = memento.ht_program_correlation(a, progs, ['g0'], 'condition', 'donor', **kwargs)
    pd.testing.assert_frame_equal(full, small, rtol=1e-10)


def test_validation(data):
    a, progs = data
    with pytest.raises(ValueError, match='backend'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', backend='tpu')
    with pytest.raises(ValueError, match='Nothing to resample'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', resample_cells=False)
    with pytest.raises(ValueError, match='resample_cells'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', resample_cells='yes')
    with pytest.raises(ValueError, match='label columns'):
        memento.ht_program_correlation(a, progs, ['g0'], 'tissue')
    with pytest.raises(ValueError, match='targets'):
        memento.ht_program_correlation(a, progs, ['nope'], 'condition')
    with pytest.raises(ValueError, match='not in adata.var'):
        memento.ht_program_correlation(a, {'p': {'nope': 1.}}, ['g0'], 'condition')
    with pytest.raises(ValueError, match='contrast'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', contrast=('a', 'c'))
    with pytest.raises(ValueError, match='scale'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', scale=[1., 0., 1.])
    with pytest.raises(ValueError, match='Reference'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', references=['g0'])
    with pytest.raises(ValueError, match='num_boot'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', num_boot=1)


def run_kernel(a, progs, kernel, **kwargs):
    """The public pipeline with an explicit kernel (lets the torch kernel run on CPU)."""
    weights, names = program._program_matrix(progs, a.var.index)
    table = program._group_table(a, 'condition', 'donor')
    targets = ['g0', 'g9']
    refs = program._references(['g10', 'g11'], ['a', 'b'], targets, a.var.index)
    position = pd.Series(np.arange(a.n_vars), index=a.var.index)
    return program._run(a, kernel, table, ['a', 'b'], [('a', 'b')], refs, targets, position, weights,
                        weights.multiply(weights).tocsc(), names, kwargs.get('scale'), kwargs.get('num_boot', 20),
                        kwargs.get('resample_cells', False), True, 9, True)


@pytest.mark.parametrize('scale', [None, np.array([2., 3., 5.])])
def test_torch_kernel_matches_numpy(data, scale):
    torch = pytest.importorskip('torch')
    a, progs = data
    cpu, cpu_draws = run_kernel(a, progs, program._NumpyKernel(), scale=scale)
    for budget in (2**30, 2**12):                                   # one batch, then one program per batch
        got, got_draws = run_kernel(a, progs, program._TorchKernel('cpu', budget), scale=scale)
        for key, value in cpu_draws.items():
            np.testing.assert_allclose(got_draws[key], value, rtol=2e-4, atol=2e-5, equal_nan=True)
        np.testing.assert_allclose(got.coef, cpu.coef, rtol=2e-4, atol=2e-5, equal_nan=True)
    kernel = program._TorchKernel('cpu', 2**30)
    w = kernel.cell_weights(7, np.array([0, 1, 3, 2]), kernel.generator(5)).numpy()
    np.testing.assert_array_equal(w.sum(1), [0, 7, 21, 14])
    w = kernel.cell_weights(5, np.full(20000, 2), kernel.generator(6)).numpy()
    np.testing.assert_allclose(w.mean(0), 2, atol=.05)
    np.testing.assert_allclose(np.cov(w.T, bias=True), 2 * (np.eye(5) - np.ones((5, 5)) / 5), atol=.06)
    # cell resampling: different streams, same distribution
    _, a_draws = run_kernel(a, progs, program._NumpyKernel(), resample_cells=True, num_boot=400)
    _, b_draws = run_kernel(a, progs, program._TorchKernel('cpu', 2**30), resample_cells=True, num_boot=400)
    for key in a_draws:
        x, y = a_draws[key], b_draws[key]
        np.testing.assert_allclose(y[0], x[0], rtol=2e-4, atol=2e-5, equal_nan=True)
        sx, sy = np.nanstd(x[1:], axis=0), np.nanstd(y[1:], axis=0)
        ok = np.isfinite(sx)
        np.testing.assert_allclose(sy[ok], sx[ok], rtol=.25)


def test_gpu_api(data):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    a, progs = data
    kwargs = dict(references=['g10', 'g11'], contrast=('a', 'b'), num_boot=300, random_state=2, resample_cells=True)
    before = torch.cuda.get_rng_state().clone()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    gpu = memento.ht_program_correlation(a, progs, ['g0', 'g9'], 'condition', 'donor', backend='gpu', **kwargs)
    again = memento.ht_program_correlation(a, progs, ['g0', 'g9'], 'condition', 'donor', backend='gpu',
                                           gpu_memory_budget=1, **kwargs)
    cpu = memento.ht_program_correlation(a, progs, ['g0', 'g9'], 'condition', 'donor', **kwargs)
    assert torch.equal(before, torch.cuda.get_rng_state()) and torch.backends.cuda.matmul.allow_tf32 == tf32
    np.testing.assert_allclose(gpu.coef, cpu.coef, rtol=2e-4, atol=2e-5, equal_nan=True)
    np.testing.assert_allclose(again.coef, gpu.coef, rtol=2e-4, atol=2e-5, equal_nan=True)
    ok = np.isfinite(cpu.se)
    np.testing.assert_allclose(gpu.se[ok], cpu.se[ok], rtol=.3)
    exact = dict(kwargs, resample_cells=False)
    g = memento.ht_program_correlation(a, progs, ['g0', 'g9'], 'condition', 'donor', backend='gpu', **exact)
    c = memento.ht_program_correlation(a, progs, ['g0', 'g9'], 'condition', 'donor', **exact)
    np.testing.assert_allclose(g.se, c.se, rtol=2e-3, atol=1e-5, equal_nan=True)
    assert gpu.attrs['memento']['backend'] == 'gpu'
    with pytest.raises(ValueError, match='CUDA device'):
        memento.ht_program_correlation(a, progs, ['g0'], 'condition', backend='gpu', gpu_device='cpu')
