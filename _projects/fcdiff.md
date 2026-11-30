---
layout: page
title: Flat-Consensus Diffusion (FCDiff)
description: Robust feature transformation search under noisy downstream evaluators
importance: 1
category: work
related_publications: true
---

Data reshaping searches for a sequence of feature transformations that improves a downstream
model. The reward comes from a downstream evaluator, and that evaluator is noisy, so a search
that chases the single highest score often lands on a sharp peak created by noise.

FCDiff casts this search as reward-guided diffusion in a latent space and looks for regions of
the reward landscape that are both flat and agreed upon. At the micro level, it guides generation
with smoothed, Monte Carlo averaged gradients, which steer away from sharp, noise-driven peaks.
At the macro level, it aggregates multiple search trajectories with a weighted barycenter, which
keeps the regions most runs agree on and discards outlier trajectories. Across eight datasets
under heavy-tailed evaluator noise, FCDiff is more reliable and more accurate than automated
feature engineering and generative baselines. {% cite cao2026flatconsensus %}
