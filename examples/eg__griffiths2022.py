"""
.. _ex-griffiths2022:

==============================================================
Replicating Griffiths et al. 2022
==============================================================

This example replicates the main results of Griffiths et al. (2022), the
paper that introduced the WhoBPyT approach: fitting a connectome-based
neural mass model to resting-state fMRI by gradient descent, using automatic
differentiation in PyTorch. If you use this code, please cite the paper:

Griffiths J.D., Wang Z., Ather S.H., Momi D., Rich S., Diaconescu A.,
McIntosh A.R., Shen K. (2022).
"Deep Learning-Based Parameter Estimation for Neurophysiological Models of
Neuroimaging Data." bioRxiv,
`doi: 10.1101/2022.05.19.492664 <https://doi.org/10.1101/2022.05.19.492664>`_.

.. note::

   To reproduce the published results exactly, this example uses the
   original model code from the paper, kept in ``whobpyt.depr.griffiths2022``.
   That code differs from the current WhoBPyT API. To learn the current API,
   start with :ref:`ex-getting-started`.
"""
# sphinx_gallery_thumbnail_number = 7

# %% [markdown]
# 0. Overview
# ---------------------------------------------------
#
# The paper models each brain region as a reduced Wong-Wang (RWW) neural
# mass with an excitatory (E) and an inhibitory (I) population. Regions are
# coupled through the structural connectome (anatomical connectivity, AC),
# and a Balloon-Windkessel haemodynamic model turns neural activity into
# BOLD. Four parameters are estimated: the global coupling :math:`g` and the
# local gains :math:`g_{EE}`, :math:`g_{IE}` and :math:`g_{EI}`. The
# connectome weights can also be estimated, as multiplicative gains on the
# empirical AC.
#
# The model is written as a recurrent network in PyTorch. It is fitted by
# simulating short windows (batches) of BOLD, comparing their functional
# connectivity (FC) with the empirical FC, and updating the parameters with
# ADAM. The loss is the FC mismatch plus priors on the parameters. The prior
# on :math:`g_{IE}` and :math:`g_{EI}` comes from a bifurcation analysis of
# a single node.
#
# This example reproduces:
#
# * **Figure 2** - bifurcation analysis of an isolated RWW node.
# * **Figure 3** - fits to synthetic data (50 synthetic subjects).
# * **Figure 4** - fits to resting-state fMRI from the Human Connectome
#   Project (HCP), including a seed-based default-mode map.
#
# Fitting is slow (about 30 minutes per subject for 20 epochs on a CPU). The example therefore runs one short fit to show
# the procedure, then loads the full-length results from the example
# dataset to make the figures.

# %%  [markdown]
# 1. Setup
# --------------------------------------------------
# Imports:
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from nilearn import plotting

from whobpyt.datasets.fetchers import fetch_eggriffiths2022
from whobpyt.depr.griffiths2022.bifurcation import find_fixed_points
from whobpyt.depr.griffiths2022.data import load_legacy_ts
from whobpyt.depr.griffiths2022.rww import RNNWWD, Model_fitting
from whobpyt.depr.griffiths2022.rww_numpy import WWD_test

np.random.seed(0)
torch.manual_seed(0)


# A few helpers used throughout.
def normalize_sc(weights):
    """Symmetrize, remove the diagonal, log-transform and unit-normalize."""
    sc = 0.5 * (weights + weights.T)
    sc = sc - np.diag(np.diag(sc))
    sc = np.log1p(sc)
    return sc / np.linalg.norm(sc)


def estimated_sc(sc, gains):
    """AC after applying fitted connection gains, as in the model.

    ``gains`` is a symmetric matrix of the fitted gains. The model scales
    each connection by ``1 + tanh(gain)``, then symmetrizes and normalizes.
    """
    w = (1 + np.tanh(gains)) * sc
    w = 0.5 * (w + w.T)
    return w / np.linalg.norm(w)


def gains_to_matrix(lower, n):
    """Fill a symmetric matrix from its lower-triangle values."""
    m = np.zeros((n, n))
    m[np.tril_indices(n, -1)] = lower
    return m + m.T


def offdiag(mat):
    """Return a copy with the diagonal set to zero, for display."""
    return mat - np.diag(np.diag(mat))


# %%  [markdown]
# 2. Download data
# --------------------------------------------------
# The example dataset is on OSF. It contains:
#
# * ``hagmann/`` - the 66-region Hagmann connectome, the synthetic BOLD
#   data, and the fitting results for 50 synthetic subjects.
# * ``hcp/`` - structural connectivity and resting-state BOLD for HCP
#   subjects in the 83-region Lausanne 2008 parcellation, and fsaverage5
#   surfaces for plotting.
# * ``hcp_fits/`` - full-length fitting results for three HCP subjects.
# * ``bifurcation_results.npz`` - the single-node regime map for Figure 2B.
eg_dir = fetch_eggriffiths2022()
hagmann_dir = os.path.join(eg_dir, 'hagmann')
hcp_dir = os.path.join(eg_dir, 'hcp')

# %%  [markdown]
# 3. Figure 2: bifurcation analysis of a single node
# --------------------------------------------------
# Before fitting whole-brain networks, the paper studies one isolated RWW
# node. For each parameter setting we find all fixed points of the two-state
# (E, I) system and check their stability from the eigenvalues of the
# Jacobian. Where there are two stable fixed points the node is *bistable*.
#
# These are the node parameters (the ``param`` values used in the paper):
param = {
    # Excitatory population
    'W_E': 1.,                # scale of the external input
    'tau_E': 100.,            # decay time (ms)
    'gamma_E': 0.641 / 1000.,  # kinetic parameter
    # Inhibitory population
    'W_I': 0.7,
    'tau_I': 10.,
    'gamma_I': 1. / 1000.,
    # External input
    'I_0': 0.2,
    # Local coupling gains
    'g_EE': 0.5,              # E -> E (self-excitation)
    'g_IE': 0.14,             # I -> E
    'g_EI': 0.15,             # E -> I
    # Firing-rate (transfer) function
    'aE': 310, 'bE': 125, 'dE': 0.16,
    'aI': 615, 'bI': 177, 'dI': 0.087,
}

# %%  [markdown]
# 3.1 Figure 2A: bistability as a function of :math:`I_0` and :math:`g_{EE}`
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# We sweep the external input :math:`I_0` (with :math:`g_{EE}=0.5`) and the
# self-excitation :math:`g_{EE}` (with :math:`I_0=0.2`) and plot the
# excitatory activity :math:`E^*` at each fixed point.
sweeps = {
    'I_0': (np.linspace(0.0, 0.6, 121), '$I_0$'),
    'g_EE': (np.linspace(0.0, 1.5, 151), '$g_{EE}$'),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, (values, label)) in zip(axes, sweeps.items()):
    stable, unstable = [], []
    for v in values:
        p = dict(param, **{name: v})
        for E, I, is_stable in find_fixed_points(p):
            (stable if is_stable else unstable).append((v, E))
    stable, unstable = np.array(stable), np.array(unstable)
    ax.plot(stable[:, 0], stable[:, 1], '.', color='tab:green', ms=4,
            label='stable fixed point')
    ax.plot(unstable[:, 0], unstable[:, 1], '.', color='tab:red', ms=4,
            label='unstable fixed point')
    bistable = np.unique(unstable[:, 0])
    ax.axvspan(bistable.min(), bistable.max(), color='0.9', zorder=0,
               label='bistable')
    ax.set_xlabel(label, fontsize=13)
    ax.set_ylabel('$E^*$', fontsize=13)
    print(f'{name}: bistable for {bistable.min():.3f} <= {name} <= {bistable.max():.3f}')
axes[0].legend(loc='center right')
axes[0].set_title('Fixed points vs. $I_0$ ($g_{EE}=0.5$)')
axes[1].set_title('Fixed points vs. $g_{EE}$ ($I_0=0.2$)')
fig.suptitle('Figure 2A: bifurcation diagrams of an isolated RWW node')
fig.tight_layout()
plt.show()

# %%
# The node is bistable (two stable fixed points separated by an unstable
# one) over a range of :math:`I_0`, and above a critical :math:`g_{EE}`.

# %%  [markdown]
# 3.2 Figure 2B: regimes in the :math:`g_{IE}`-:math:`g_{EI}` plane
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The same analysis over a 50 x 50 grid of the local inhibitory gains takes
# a few minutes, so we load the pre-computed result. ``c`` is the number of
# stable fixed points at each grid point: 1 is the monostable regime (I),
# 2 the bistable regime (II).
bif = np.load(os.path.join(eg_dir, 'bifurcation_results.npz'))

fig, ax = plt.subplots(figsize=(6, 4.5))
sc_plot = ax.scatter(bif['gIE_good'], bif['gEI_good'], c=bif['c'], cmap='bwr',
                     vmin=1, vmax=2, s=12, alpha=0.6)
ax.set_xlabel('$g_{IE}$', fontsize=13)
ax.set_ylabel('$g_{EI}$', fontsize=13)
cbar = fig.colorbar(sc_plot, ax=ax, ticks=[1, 2])
cbar.set_label('number of stable fixed points')
ax.text(1.25, 1.25, 'I', fontsize=15, weight='bold')
ax.text(0.1, 0.1, 'II', fontsize=15, weight='bold')
ax.set_title('Figure 2B: regimes over $g_{IE}$, $g_{EI}$\n'
             '($g_{EE}=0.5$, $I_0=0.2$)')
fig.tight_layout()
plt.show()

# %%
# The boundary between the two regimes is what the fitted network model's
# prior on :math:`(g_{IE}, g_{EI})` is built from: a quadratic curve with
# learnable coefficients (``sup_ca``, ``sup_cb``, ``sup_cc`` in ``RNNWWD``).

# %%  [markdown]
# 4. Figure 3: fitting synthetic data
# --------------------------------------------------
# To test the method, the paper simulates BOLD data from the model with known
# parameters on the 66-region Hagmann connectome, then fits the model to
# that data, giving it the template connectome with a small amount of
# random noise added.
#
# 4.1 Synthetic ground truth
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The synthetic data were generated with the NumPy simulator ``WWD_test``
# using these parameter values:
true_params = {'g': 82., 'gEE': 2.5, 'gIE': 0.4473, 'gEI': 0.501}

sc_true = normalize_sc(np.loadtxt(os.path.join(hagmann_dir, 'weights.txt')))
n_syn = sc_true.shape[0]
mask_syn = np.tril_indices(n_syn, -1)

# Simulating 1200 TRs takes a few seconds. Here we regenerate a short
# stretch to show how the data were made.
sim = WWD_test(true_params['g'], true_params['gEE'], true_params['gIE'],
               true_params['gEI'], sc_true, step_size=0.05, node_size=n_syn,
               Tr=0.75)
bold_demo = sim.generate_bold(400)
print('simulated BOLD:', bold_demo.shape, '(TRs x regions)')

# The dataset holds the 1200-TR synthetic BOLD used in the paper.
bold_syn = np.loadtxt(os.path.join(hagmann_dir, 'bold_connectivity_66.txt'))
fc_true = np.corrcoef(bold_syn.T)

# %%  [markdown]
# 4.2 Fit the model to the synthetic data (short demonstration)
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The model is given the noisy connectome that was used for the
# synthetic fits (``Syn_sc``), and is allowed to adjust it through the
# connection gains (``fit_gains=True``). The data are split into batches of
# 20 TRs; each epoch is one pass through the 1200-TR series.
#
# The synthetic fits below used 20 epochs. To keep this example quick we
# run 2; the full results for 50 synthetic subjects are loaded in the next
# section.
# ``output_train`` holds the simulated BOLD and the parameter values after
# every batch (keys ``'simBOLD'``, ``'g'``, ``'gEE'``, ``'gIE'``, ``'gEI'``,
# ``'gains'``).
syn_sc_start = np.load(os.path.join(hagmann_dir, 'Syn_sc.npy'),
                       allow_pickle=True).item()['sub_0']

num_epochs = 2   # the synthetic fits below used 20
model = RNNWWD(input_size=2, node_size=n_syn, batch_size=20, step_size=0.05,
               tr=0.75, sc=syn_sc_start, fit_gains=True,
               g_mean_ini=80, g_std_ini=0.1, gEE_mean_ini=2.5, gEE_std_ini=0.1)
fitter = Model_fitting(model, bold_syn / np.max(bold_syn), num_epochs)
output_train = fitter.train()

# %%  [markdown]
# 4.3 Load the full results for 50 synthetic subjects
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Each "subject" is an independent 20-epoch fit to the same synthetic data
# from a different random start. The files contain, for every subject, the
# parameter traces over training (``Syn_fitparas``: 1201 updates x
# [g, gEE, gIE, gEI]), the fitted connection gains (``Syn_sc_mod``), the
# connectome given to the model (``Syn_sc``) and the simulated FC
# (``Syn_fc_sim``).
def load_dict(name):
    return np.load(os.path.join(hagmann_dir, name), allow_pickle=True).item()


syn_params = load_dict('Syn_fitparas.npy')
syn_gains = load_dict('Syn_sc_mod.npy')
syn_sc = load_dict('Syn_sc.npy')
syn_fc = load_dict('Syn_fc_sim.npy')
subjects = sorted(syn_params, key=lambda s: int(s.split('_')[1]))

# Parameter estimates: the mean over the last 100 updates of each fit.
est = np.array([syn_params[s][-100:].mean(0) for s in subjects])
sc_est = {s: estimated_sc(syn_sc[s], syn_gains[s]) for s in subjects}

r_fc = np.array([np.corrcoef(syn_fc[s][mask_syn], fc_true[mask_syn])[0, 1]
                 for s in subjects])
r_sc_est = np.array([np.corrcoef(sc_est[s][mask_syn], sc_true[mask_syn])[0, 1]
                     for s in subjects])
print(f'FC fit (r, simulated vs true):        {r_fc.mean():.2f} '
      f'(range {r_fc.min():.2f}-{r_fc.max():.2f})')
print(f'AC, estimated vs true (r):             {r_sc_est.mean():.2f}')

# %%  [markdown]
# 4.4 Figure 3A: empirical vs. estimated values for an example subject
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Scatter plots of the synthetic "empirical" AC and FC values against the
# estimates from the final fitted model, for one exemplary subject (here,
# the one with the best FC fit).
best = subjects[int(np.argmax(r_fc))]
i_best = subjects.index(best)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
axes[0].scatter(sc_true[mask_syn], sc_est[best][mask_syn], s=5, alpha=0.4)
axes[0].set_xlabel('empirical AC')
axes[0].set_ylabel('simulated AC')
axes[0].set_title(f'AC (r = {r_sc_est[i_best]:.2f})')
axes[1].scatter(fc_true[mask_syn], syn_fc[best][mask_syn], s=5, alpha=0.4)
axes[1].set_xlabel('empirical FC')
axes[1].set_ylabel('simulated FC')
axes[1].set_title(f'FC (r = {r_fc[i_best]:.2f})')
fig.suptitle(f'Figure 3A: synthetic data, {best}')
fig.tight_layout()
plt.show()

# %%  [markdown]
# 4.5 Figure 3B: the same values as matrices
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
vmax = max(sc_true.max(), sc_est[best].max())
for ax, m, title in [(axes[0], sc_true, 'Empirical AC'),
                     (axes[1], sc_est[best], 'Simulated AC')]:
    ax.imshow(m, cmap='viridis', vmin=0, vmax=vmax)
    ax.set_title(title)
for ax, m, title in [(axes[2], fc_true, 'Empirical FC'),
                     (axes[3], syn_fc[best], 'Simulated FC')]:
    ax.imshow(offdiag(m), cmap='bwr', vmin=-1, vmax=1)
    ax.set_title(title)
for ax in axes:
    ax.set_xticks([]), ax.set_yticks([])
fig.suptitle(f'Figure 3B: synthetic data, {best}')
fig.tight_layout()
plt.show()

# %%  [markdown]
# 4.6 Figure 3C: parameter estimation error across subjects
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
param_names = ['g', 'gEE', 'gIE', 'gEI']
param_labels = ['$g$', '$g_{EE}$', '$g_{IE}$', '$g_{EI}$']

fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for i, (ax, name, label) in enumerate(zip(axes, param_names, param_labels)):
    err = est[:, i] - true_params[name]   # estimate minus target
    ax.hist(err, bins=15, color='tab:red', alpha=0.7)
    ax.axvline(0, color='k', ls='--')
    ax.set_title(label)
    ax.set_xlabel('estimate - target')
    print(f'{name:>4}: true {true_params[name]:.4f}, '
          f'estimate {est[:, i].mean():.4f} +/- {est[:, i].std():.4f}')
axes[0].set_ylabel('subjects')
fig.suptitle('Figure 3C: parameter estimation error (50 synthetic subjects)')
fig.tight_layout()
plt.show()

# %%  [markdown]
# 4.7 Figure 3D: distribution of FC values
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
fig, ax = plt.subplots(figsize=(6, 4))
bins = np.linspace(-0.5, 1, 61)
ax.hist(fc_true[mask_syn], bins=bins, density=True, alpha=0.6,
        label='true FC')
ax.hist(np.concatenate([syn_fc[s][mask_syn] for s in subjects]), bins=bins,
        density=True, alpha=0.6, label='simulated FC (all subjects)')
ax.set_xlabel('FC (Pearson r)')
ax.set_ylabel('density')
ax.legend()
ax.set_title('Figure 3D: true vs. simulated FC values')
fig.tight_layout()
plt.show()

# %%  [markdown]
# 5. Figure 4: fitting HCP resting-state fMRI
# --------------------------------------------------
# The paper then fits the model to resting-state fMRI from HCP subjects,
# using each subject's own diffusion-MRI connectome in the 83-region
# Lausanne 2008 parcellation (68 cortical and 15 subcortical regions).
#
# 5.1 How the fits were made
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The fits loaded below were made with the same code as above, with 20
# epochs (longer fits may improve the match to the empirical FC). For one
# subject this looks like:
#
# .. code-block:: python
#
#    sc = normalize_sc(np.loadtxt(os.path.join(hcp_dir, f'weights_{sub}.txt')))
#    ts = load_legacy_ts(os.path.join(
#        hcp_dir, f'{sub}_rfMRI_REST1_LR_hpc200_clean__l2k8_sc33_ts.pkl'))
#    model = RNNWWD(2, 83, 20, 0.05, 0.75, sc, True, g_mean_ini=80,
#                   g_std_ini=0.1, gEE_mean_ini=2.5, gEE_std_ini=0.1)
#    fitter = Model_fitting(model, ts / np.max(ts), 20)
#    output_train = fitter.train()
#    output_test = fitter.test(60)   # simulate 60 x 20 = 1200 new TRs
#
# The FC of ``output_test['simBOLD']``, a fresh simulation with the fitted
# parameters, is what we compare with the empirical FC.
hcp_subjects = ['100307', '148941', '149842']

# Region order of the Lausanne 2008 (scale 33) parcellation: 34 left
# cortical, 7 left subcortical, 34 right cortical, 8 right subcortical and
# brainstem.
n_hcp = 83
mask_hcp = np.tril_indices(n_hcp, -1)

hcp = {}
for sub in hcp_subjects:
    ts = load_legacy_ts(os.path.join(
        hcp_dir, f'{sub}_rfMRI_REST1_LR_hpc200_clean__l2k8_sc33_ts.pkl'))
    fit = np.load(os.path.join(eg_dir, 'hcp_fits', f'fit_{sub}.npz'))
    sc = fit['sc']
    hcp[sub] = {
        'sc': sc,
        'sc_est': estimated_sc(sc, gains_to_matrix(fit['gains'], n_hcp)),
        'fc_emp': np.corrcoef(ts.T),
        'fc_sim': np.corrcoef(fit['bold_test']),
        'params': {k: float(fit[k][-100:].mean()) for k in param_names},
    }
    r = np.corrcoef(hcp[sub]['fc_emp'][mask_hcp],
                    hcp[sub]['fc_sim'][mask_hcp])[0, 1]
    hcp[sub]['r'] = r
    p = hcp[sub]['params']
    print(f'subject {sub}: FC fit r = {r:.2f}; g = {p["g"]:.1f}, '
          f'gEE = {p["gEE"]:.2f}, gIE = {p["gIE"]:.3f}, gEI = {p["gEI"]:.3f}')

# %%  [markdown]
# 5.2 Figure 4A: example subjects
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# For each subject: the empirical and estimated AC, the empirical and
# simulated FC, and the empirical vs. simulated FC values.
fig, axes = plt.subplots(len(hcp_subjects), 5, figsize=(17, 3.4 * len(hcp_subjects)))
for row, sub in zip(axes, hcp_subjects):
    d = hcp[sub]
    vmax = max(d['sc'].max(), d['sc_est'].max())
    for ax, m, title in [(row[0], d['sc'], 'Empirical AC'),
                         (row[1], d['sc_est'], 'Estimated AC')]:
        ax.imshow(m, cmap='viridis', vmin=0, vmax=vmax)
        ax.set_title(title)
    for ax, m, title in [(row[2], d['fc_emp'], 'Empirical FC'),
                         (row[3], d['fc_sim'], 'Simulated FC')]:
        ax.imshow(offdiag(m), cmap='bwr', vmin=-1, vmax=1)
        ax.set_title(title)
    for ax in row[:4]:
        ax.set_xticks([]), ax.set_yticks([])
    row[0].set_ylabel(f'subject {sub}', fontsize=12)
    row[4].scatter(d['fc_emp'][mask_hcp], d['fc_sim'][mask_hcp], s=3, alpha=0.3)
    row[4].set_xlabel('empirical FC')
    row[4].set_ylabel('simulated FC')
    row[4].set_title(f'r = {d["r"]:.2f}')
fig.suptitle('Figure 4A: model fits to HCP resting-state fMRI')
fig.tight_layout()
plt.show()

# %%  [markdown]
# 5.3 Figure 4B: seed-based FC from the right precuneus
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The precuneus is a core node of the default mode network (DMN). We plot
# the FC between the right precuneus and every cortical region, for the
# empirical (left) and simulated (right) data, for the subject in the top
# row of Figure 4A, on the fsaverage5 cortical surface.
#
# The 68 cortical Lausanne regions are the Desikan-Killiany regions, so we
# map them to the surface with the FreeSurfer ``aparc`` annotation.
# ``lausanne_idx[k]`` is the Lausanne region for ``aparc`` label ``k``
# (left hemisphere labels 0-35, then right hemisphere labels 0-35); -1 marks
# labels with no Lausanne region (``unknown``, ``corpuscallosum``).
lausanne_idx = np.array([
    -1, 30, 12, 8, -1, 20, 26, 24, 18, 28, 14, 22, 0, 23, 3, 29, 25, 10,
    5, 1, 4, 21, 15, 13, 9, 19, 11, 6, 7, 17, 31, 16, 2, 27, 32, 33,
    -1, 71, 53, 49, -1, 61, 67, 65, 59, 69, 55, 63, 41, 64, 44, 70, 66, 51,
    46, 42, 45, 62, 56, 54, 50, 60, 52, 47, 48, 58, 72, 57, 43, 68, 73, 74])

_, _, aparc_names = nib.freesurfer.read_annot(os.path.join(hcp_dir, 'fsav5_lh.aparc.annot'))
seed_aparc = 36 + [n.decode() for n in aparc_names].index('precuneus')
seed = lausanne_idx[seed_aparc]
print('seed: right precuneus, Lausanne region', seed)


def region_to_vertices(values, hemi):
    """Map 83 region values to fsaverage5 vertices of one hemisphere."""
    labels, _, _ = nib.freesurfer.read_annot(
        os.path.join(hcp_dir, f'fsav5_{hemi}.aparc.annot'))
    offset = 0 if hemi == 'lh' else 36
    out = np.full(labels.shape, np.nan)
    for k in range(36):
        idx = lausanne_idx[offset + k]
        if idx >= 0:
            out[labels == k] = values[idx]
    return out


sub = hcp_subjects[0]
seed_maps = {'Empirical': hcp[sub]['fc_emp'][seed].copy(),
             'Simulated': hcp[sub]['fc_sim'][seed].copy()}
for m in seed_maps.values():
    m[seed] = np.nan  # hide the seed itself

panels = [('lh', 'lateral'), ('lh', 'medial'),
          ('rh', 'lateral'), ('rh', 'medial')]
fig, axes = plt.subplots(len(panels), 2, figsize=(9, 13),
                         subplot_kw={'projection': '3d'})
for col, (kind, values) in enumerate(seed_maps.items()):
    vmax = np.nanmax(np.abs(values))
    for row, (hemi, view) in enumerate(panels):
        plotting.plot_surf_stat_map(
            os.path.join(hcp_dir, f'fsav5_{hemi}.inflated'),
            region_to_vertices(values, hemi),
            hemi='left' if hemi == 'lh' else 'right', view=view, cmap='bwr',
            vmax=vmax, colorbar=False, axes=axes[row, col], figure=fig)
    axes[0, col].set_title(f'{kind} FC', fontsize=13)
fig.suptitle(f'Figure 4B: right-precuneus seed FC, subject {sub}')
plt.show()

# %%
# How similar are the two maps across cortical regions?
cortex = [i for i in list(range(34)) + list(range(41, 75)) if i != seed]
r_seed = np.corrcoef(hcp[sub]['fc_emp'][seed, cortex],
                     hcp[sub]['fc_sim'][seed, cortex])[0, 1]
print(f'empirical vs. simulated seed map, r = {r_seed:.2f}')

# %%  [markdown]
# 6. Summary
# --------------------------------------------------
# * A single RWW node is monostable or bistable depending on its input and
#   local gains (Figure 2). The boundary between these regimes defines the
#   prior used when fitting the network model.
# * On synthetic data, gradient-based fitting recovers the global coupling
#   and the inhibitory gains closely and :math:`g_{EE}` less precisely, and
#   the simulated FC matches the synthetic FC (Figure 3).
# * On HCP resting-state fMRI, the fitted models reproduce the empirical FC
#   (Figure 4A) and the right-precuneus seed map (Figure 4B).
#
# References
# ^^^^^^^^^^
# Griffiths J.D., Wang Z., Ather S.H., Momi D., Rich S., Diaconescu A.,
# McIntosh A.R., Shen K. (2022). Deep Learning-Based Parameter Estimation for
# Neurophysiological Models of Neuroimaging Data. bioRxiv.
# doi:10.1101/2022.05.19.492664
#
# Deco G., Ponce-Alvarez A., Hagmann P., Romani G.L., Mantini D., Corbetta M.
# (2014). How local excitation-inhibition ratio impacts the whole brain
# dynamics. Journal of Neuroscience, 34(23), 7886-7898.
