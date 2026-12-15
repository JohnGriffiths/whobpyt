Overview
========

Whole-Brain Modelling in PyTorch (WhoBPyT) is a Python package for fitting
whole-brain models to neuroimaging data. A whole-brain model couples one
small model of neural population activity per brain region through the
connectome, and adds a measurement model that turns that activity into what
a scanner or an EEG cap records.

WhoBPyT writes these models in `PyTorch <https://pytorch.org>`__. The
simulation is then differentiable, so parameters can be fitted the way deep
networks are trained: by back-propagating the mismatch between simulated
and recorded data through the simulation. This is the deep-learning approach
introduced in Griffiths et al. (2022). On top of it, WhoBPyT gives Bayesian
posteriors: how well each parameter is pinned down by the data, not just a
best guess.


What you need
-------------

All in one consistent parcellation (for example the 200-region Schaefer
atlas):

* a structural connectivity matrix (regions × regions);
* for M/EEG, a distance matrix (for conduction delays) and a lead field
  (channels × regions);
* the recording, pre-processed into a channels × samples array: an evoked
  response for EEG/MEG, or a BOLD time series for fMRI.

The :doc:`datasets` page lists ready-made example data.


How a project goes
------------------

#. **Choose a model** for your data: ``JansenRit`` for M/EEG and TMS-EEG,
   ``WongWang`` for BOLD fMRI, ``LinearNetwork`` as a simple baseline.
#. **Declare the parameters**: which are fixed, which are fitted, their
   allowed range and their prior.
#. **Simulate** to check the model behaves sensibly before fitting.
#. **Fit and get a posterior.** For evoked responses, gradient fitting with
   a noise-aware likelihood, then a Laplace posterior. For noise-driven data
   such as resting fMRI, neural posterior estimation (a neural network
   trained on simulations).
#. **Check the result**: does the fitted model reproduce the data, and how
   certain are the parameters?

The :ref:`getting started tutorial <ex-getting-started>` walks through
these steps on a toy network in a few minutes on a laptop. The :ref:`cookbook <cookbook>`
has short recipes for each step.


A word of caution
-----------------

The result of a fit is a set of parameters, ideally with their
uncertainty. Before reading too much into them, check that they reproduce
the same behaviour in another implementation of the model: the PyTorch
versions may include default or optional modifications (such as saturating
nonlinearities that keep the simulation stable) that deviate from the
original model's dynamics.

If you use WhoBPyT, please cite the papers listed on the :doc:`cite` page.
