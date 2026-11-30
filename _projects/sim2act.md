---
layout: page
title: Sim2Act
description: Robust simulation-to-decision learning under simulator uncertainty
importance: 2
category: work
related_publications: true
---

Simulators learned from noisy or biased real-world data can make large errors exactly in the
state-action regions that decide which action is best. These errors reshuffle action rankings
and destabilize the learned policy. Optimizing average simulator accuracy does not fix this, and
conservative regularization tends to throw away risky but valuable actions.

Sim2Act addresses both sides. An adversarial calibration step re-weights simulation errors toward
decision-critical state-action pairs, so the simulator is most accurate where decisions depend on
it. A group-relative perturbation strategy then stabilizes policy learning under the remaining
simulator uncertainty without imposing overly pessimistic constraints. On several supply chain
benchmarks, Sim2Act yields more robust simulation and more stable decisions under both structured
and unstructured perturbations. {% cite cao2026sim2act %}
