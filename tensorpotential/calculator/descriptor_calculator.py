"""Descriptor extraction and POPS uncertainty quantification for GRACE.

This module provides

* :class:`FeatureComputeFunction` -- a model compute function that, in addition
  to energy/forces/stress, exposes per-atom *descriptors*:

    - the post-``tanh`` hidden layer of the final ``LinMLPOut2ScalarTarget``
      read-out (64-dim for ``GRACE-2L-UEA-large``), used as the regression
      features for the POPS corrector, and
    - the lower-level invariant layer features (``rho``/``I2`` by default),
      intended for environment classification (e.g. a mixture-of-experts).

* :class:`POPSPosterior` -- a small, dependency-light container for a fitted
  POPS (Pointwise Optimal Parameter Sets) parameter posterior. It is stored as a
  *separate file* (``.npz``) so the linear corrector and its uncertainty can be
  shipped alongside, but independently of, the saved GRACE model.

* :class:`GraceDescriptorCalculator` -- an ASE calculator that returns the
  descriptors via :meth:`~GraceDescriptorCalculator.get_descriptor` and,
  optionally, applies a loaded :class:`POPSPosterior` to predict a per-structure
  energy correction together with its uncertainty.

The descriptor-extraction logic mirrors ``feature_calc.py`` /
``test_pops_corrector.ipynb`` but is packaged as reusable, model-agnostic code.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import numpy as np
import tensorflow as tf

from ase.calculators.calculator import all_changes

from tensorpotential import constants
from tensorpotential.tpmodel import (
    ComputeFunction,
    execute_instructions,
    compute_structure_virials_from_pair_forces,
)
from tensorpotential.functions.nn import scalar_rms_ln
from tensorpotential.calculator.asecalculator import TPCalculator

# POPS lives in a dependency-light module (numpy/scipy only) so a fitted
# posterior can be trained and applied without TensorFlow.
from tensorpotential.calculator.pops import (
    POPSPosterior,
    MoEPOPSPosterior,
    load_posterior,
    pops_regression,
    pops_predict,
)

__all__ = [
    "DESCRIPTOR",
    "DESCRIPTOR_LAYERS",
    "DESCRIPTOR_LAYERS_GRAD",
    "chemical_environment",
    "FeatureComputeFunction",
    "POPSPosterior",
    "MoEPOPSPosterior",
    "load_posterior",
    "pops_regression",
    "pops_predict",
    "GraceDescriptorCalculator",
]

# Keys under which the descriptors are exposed in the model output / ASE results.
DESCRIPTOR = "descriptor"  # post-tanh hidden features of the read-out MLP
DESCRIPTOR_LAYERS = "descriptor_layers"  # low-level invariant layer features
DESCRIPTOR_LAYERS_GRAD = "descriptor_layers_grad"  # d(layer features)/d(positions)


def chemical_environment(
    atoms,
    element_map,
    cutoff,
    normalize_neighbors: bool = True,
    include_self: bool = True,
):
    """Per-atom **geometry-free** local chemical-environment descriptor.

    For every atom this encodes *which species* surround it within ``cutoff`` --
    purely in chemical space, with all distances and angles discarded. Each row
    is ``[ own-species one-hot | neighbour-species composition ]`` over the model
    element map. Mean/sum-pooling these per-atom vectors over a structure gives a
    "bag of local chemical environments" -- strictly more informative than the
    global composition (which is just the pooled own-species one-hot) while
    remaining geometry-independent.

    Parameters
    ----------
    atoms : ase.Atoms
    element_map : dict[str, int]
        Symbol -> contiguous index (e.g. ``calc.element_map``).
    cutoff : float
        Neighbour cutoff (only connectivity is used, not the distances).
    normalize_neighbors : bool
        If True the neighbour block is a composition (fractions, coordination-
        invariant); if False it holds raw neighbour counts.
    include_self : bool
        Prepend the central-atom one-hot block.

    Returns
    -------
    ndarray of shape (n_atoms, n_elem) or (n_atoms, 2 * n_elem)
    """
    from ase.neighborlist import neighbor_list

    n_elem = len(element_map)
    s = np.array([element_map[x] for x in atoms.get_chemical_symbols()])
    n = len(atoms)

    i, j = neighbor_list("ij", atoms, cutoff)
    nbr = np.zeros((n, n_elem), dtype=float)
    if len(i):
        np.add.at(nbr, (i, s[j]), 1.0)
    if normalize_neighbors:
        tot = nbr.sum(1, keepdims=True)
        nbr = np.divide(nbr, tot, out=np.zeros_like(nbr), where=tot > 0)

    if not include_self:
        return nbr
    own = np.zeros((n, n_elem), dtype=float)
    own[np.arange(n), s] = 1.0
    return np.hstack([own, nbr])


class FeatureComputeFunction(ComputeFunction):
    """Compute energy/forces/virial *and* per-atom descriptors.

    The energy, force and virial branch is identical to
    :class:`~tensorpotential.tpmodel.ComputeStructureEnergyAndForcesAndVirial`,
    so this can be used as a drop-in replacement when building/saving a model
    while additionally exposing descriptors.

    Parameters
    ----------
    readout_name : str
        Name of the ``LinMLPOut2ScalarTarget`` read-out instruction whose first
        (post-activation) hidden layer is used as the descriptor.
    origin_keys : sequence of str
        Keys of the read-out ``origin`` instructions. Their scalar (l=0) parts
        are summed and fed to the read-out MLP, replicating
        ``LinMLPOut2ScalarTarget.frwrd``.
    layer_feature_keys : sequence of str
        Keys of the lower-level invariant layer features that are concatenated
        into :data:`DESCRIPTOR_LAYERS`.
    compute_forces : bool
        If True (default) compute forces and virial via a gradient tape. Set to
        False for pure featurization runs (energy + descriptors only): this skips
        the backward pass and is markedly faster when forces are not needed.
    compute_layer_grad : bool
        If True, additionally compute the gradient of the (summed) layer
        features w.r.t. atomic positions, exposed as :data:`DESCRIPTOR_LAYERS_GRAD`.
        This roughly doubles the cost and is off by default. Implies
        ``compute_forces``-style differentiation regardless of ``compute_forces``.
    """

    def __init__(
        self,
        readout_name: str = "LinMLPOut2ScalarTarget",
        origin_keys: Sequence[str] = ("I_nl_LN", "I_0_LN"),
        layer_feature_keys: Sequence[str] = ("rho", "I2"),
        compute_forces: bool = True,
        compute_layer_grad: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.readout_name = readout_name
        self.origin_keys = list(origin_keys)
        self.layer_feature_keys = list(layer_feature_keys)
        self.compute_forces = compute_forces
        self.compute_layer_grad = compute_layer_grad

    # Same inputs as ComputeStructureEnergyAndForcesAndVirial.
    specs = {
        constants.BOND_IND_I: {"shape": [None], "dtype": "int"},
        constants.BOND_IND_J: {"shape": [None], "dtype": "int"},
        constants.BOND_VECTOR: {"shape": [None, 3], "dtype": "float"},
        constants.ATOMIC_MU_I: {"shape": [None], "dtype": "int"},
    }

    @staticmethod
    def _as_mapping(instructions):
        """Return a name -> instruction mapping (instructions may be list/dict)."""
        if isinstance(instructions, dict):
            return instructions
        return {ins.name: ins for ins in instructions}

    def _readout_tanh(self, instructions, input_data):
        """Replicate the read-out MLP up to and including its first activation."""
        readout = self._as_mapping(instructions)[self.readout_name]

        transformed_origin = 0.0
        for key in self.origin_keys:
            full_scalar = input_data[key][:, :, 0]
            # element 0 is passed linearly; the remainder feeds the MLP
            transformed_origin = transformed_origin + full_scalar[:, 1:]

        if getattr(readout, "normalize", None) == "layer":
            n_at_b_real = input_data[constants.N_ATOMS_BATCH_REAL]
            n_at_b_total = input_data[constants.N_ATOMS_BATCH_TOTAL]
            r_map = tf.reshape(
                tf.range(n_at_b_total, delta=1, dtype=tf.int32), [-1, 1]
            )
            r_map = r_map < n_at_b_real
            transformed_origin = scalar_rms_ln(
                transformed_origin, readout.scale, r_map=r_map
            )

        # layer0 applies the (tanh) activation; this is the descriptor.
        return readout.mlp.layer0(transformed_origin)

    def _layer_features(self, input_data):
        feats = [input_data[k][:, :, 0] for k in self.layer_feature_keys]
        return tf.concat(feats, axis=1)

    def __call__(
        self,
        instructions,
        input_data: dict,
        training: bool = False,
    ):
        bond_vector = input_data[constants.BOND_VECTOR]
        differentiate = self.compute_forces or self.compute_layer_grad

        if differentiate:
            with tf.GradientTape(persistent=self.compute_layer_grad) as tape:
                tape.watch(bond_vector)
                execute_instructions(input_data, instructions, training)
                e_atomic = tf.reshape(
                    input_data[constants.PREDICT_ATOMIC_ENERGY], [-1, 1]
                )
                descriptor = self._readout_tanh(instructions, input_data)
                layer_features = self._layer_features(input_data)
        else:
            # Featurization-only: forward pass, no backward pass.
            execute_instructions(input_data, instructions, training)
            e_atomic = tf.reshape(input_data[constants.PREDICT_ATOMIC_ENERGY], [-1, 1])
            descriptor = self._readout_tanh(instructions, input_data)
            layer_features = self._layer_features(input_data)
            tape = None

        total_energy = tf.reduce_sum(e_atomic, axis=0, keepdims=True)
        nat = tf.shape(input_data[constants.ATOMIC_MU_I])[0]

        outputs = {
            constants.PREDICT_TOTAL_ENERGY: total_energy,
            constants.PREDICT_ATOMIC_ENERGY: e_atomic,
            DESCRIPTOR: descriptor,
            DESCRIPTOR_LAYERS: layer_features,
        }

        if self.compute_forces:
            pair_f = tf.negative(tape.gradient(e_atomic, bond_vector))
            total_f = tf.math.unsorted_segment_sum(
                pair_f, input_data[constants.BOND_IND_J], num_segments=nat
            ) - tf.math.unsorted_segment_sum(
                pair_f, input_data[constants.BOND_IND_I], num_segments=nat
            )
            outputs[constants.PREDICT_FORCES] = total_f
            outputs[constants.PREDICT_VIRIAL] = (
                compute_structure_virials_from_pair_forces(pair_f, input_data)
            )

        if self.compute_layer_grad:
            pair_d = tape.gradient(layer_features, bond_vector)
            d_layer = tf.math.unsorted_segment_sum(
                pair_d, input_data[constants.BOND_IND_J], num_segments=nat
            ) - tf.math.unsorted_segment_sum(
                pair_d, input_data[constants.BOND_IND_I], num_segments=nat
            )
            outputs[DESCRIPTOR_LAYERS_GRAD] = d_layer

        if tape is not None:
            del tape

        return outputs


class GraceDescriptorCalculator(TPCalculator):
    """ASE calculator exposing GRACE descriptors and an optional POPS corrector.

    The underlying saved model must have been built with
    :class:`FeatureComputeFunction` (use :meth:`from_checkpoint` to build one
    from a ``model.yaml`` + ``checkpoint``).

    Parameters
    ----------
    model : str or model instance or list thereof
        Saved descriptor model (see :class:`TPCalculator`).
    posterior : POPSPosterior or str, optional
        A POPS posterior (or path to a ``.npz`` saved with
        :meth:`POPSPosterior.save`). When given, every ``calculate`` populates
        ``results['pops_energy']`` and (if available) ``'pops_energy_std'`` /
        ``'pops_energy_max'`` / ``'pops_energy_min'``.
    apply_correction : bool
        If True and the posterior is a *correction*, add the POPS mean onto
        ``results['energy']`` (the uncorrected value is kept as
        ``results['energy_grace']``).
    descriptor_keys : sequence of str
        Which descriptor outputs to retrieve from the model.
    """

    implemented_properties = TPCalculator.implemented_properties + [
        DESCRIPTOR,
        DESCRIPTOR_LAYERS,
        "pops_energy",
        "pops_energy_std",
        "pops_energy_max",
        "pops_energy_min",
        "pops_expert",
    ]

    def __init__(
        self,
        model,
        posterior: Optional[Any] = None,
        pops_moe: Optional[Any] = None,
        temperature: float = 1.0,
        bound_quantile: Optional[float] = None,
        apply_correction: bool = False,
        descriptor_keys: Sequence[str] = (DESCRIPTOR, DESCRIPTOR_LAYERS),
        **kwargs,
    ):
        extra = list(kwargs.pop("extra_properties", []) or [])
        for key in descriptor_keys:
            if key not in extra:
                extra.append(key)
        # descriptors are per-atom -> drop padding rows automatically
        kwargs.setdefault("truncate_extras_by_natoms", True)
        super().__init__(model, extra_properties=extra, **kwargs)

        self.descriptor_keys = list(descriptor_keys)
        self.apply_correction = apply_correction
        self.temperature = temperature
        self.bound_quantile = bound_quantile
        self.posterior = None
        if posterior is not None:
            self.set_posterior(posterior)

        # POPS-MoE: explicit argument, else auto-discover a sidecar shipped inside
        # the saved-model bundle (assets.extra/pops_moe.npz, or the top level).
        # When absent the calculator behaves like a plain GRACE calculator.
        self.pops_moe = None
        if pops_moe is None and isinstance(model, str):
            for cand in (os.path.join(model, "assets.extra", "pops_moe.npz"),
                         os.path.join(model, "pops_moe.npz")):
                if os.path.isfile(cand):
                    pops_moe = cand
                    break
        if pops_moe is not None:
            self.set_pops_moe(pops_moe)

    def set_pops_moe(self, pops_moe: Any) -> None:
        """Attach a :class:`~tensorpotential.calculator.pops_moe.POPSMoE`.

        A string is treated as a path to a saved ``.npz``.
        """
        from tensorpotential.calculator.pops_moe import POPSMoE

        if isinstance(pops_moe, str):
            pops_moe = POPSMoE.load(pops_moe)
        self.pops_moe = pops_moe

    @property
    def temperature(self):
        """POPS-MoE softmax gating temperature (runtime coverage knob).

        ``T -> 0`` routes to the single most-likely class (tight bounds); larger
        ``T`` blends classes (wider, more conservative bounds, higher coverage).
        """
        return self._temperature

    @temperature.setter
    def temperature(self, value):
        self._temperature = float(value)
        # invalidate cached results so the POPS-MoE outputs refresh on next call
        if getattr(self, "atoms", None) is not None:
            self.reset()

    @property
    def bound_quantile(self):
        """POPS-MoE box trim percentile (runtime sharpness knob).

        ``None`` uses the model's stored default. ``0`` is the exact min/max
        bounding box; a small value (e.g. ``0.001`` -> 0.1-99.9th percentile)
        trims the extreme interpolators for tighter, near-calibrated intervals.
        """
        return self._bound_quantile

    @bound_quantile.setter
    def bound_quantile(self, value):
        self._bound_quantile = None if value is None else float(value)
        if getattr(self, "atoms", None) is not None:
            self.reset()

    def set_posterior(self, posterior: Any) -> None:
        """Attach a :class:`POPSPosterior`/:class:`MoEPOPSPosterior`.

        A string is treated as a path to a saved ``.npz`` and auto-detected as a
        single or mixture-of-experts posterior.
        """
        if isinstance(posterior, str):
            posterior = load_posterior(posterior)
        self.posterior = posterior

    def _energy_descriptor_key(self) -> str:
        if isinstance(self.posterior, MoEPOPSPosterior):
            return self.posterior.energy_descriptor
        return self.posterior.descriptor

    def get_chemistry(self, atoms=None, normalize: bool = True) -> np.ndarray:
        """Per-structure chemistry descriptor: the element composition vector.

        Returns a vector over the model's element map (ordered by element index)
        holding the fraction (or count, if ``normalize=False``) of each species.
        This is the model-free "just chemistry" descriptor used to gate the
        mixture-of-experts POPS corrector.
        """
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise ValueError("No atoms provided and none attached to the calculator.")
        comp = np.zeros(len(self.element_map), dtype=float)
        for sym in atoms.get_chemical_symbols():
            comp[self.element_map[sym]] += 1.0
        if normalize and comp.sum() > 0:
            comp /= comp.sum()
        return comp

    def get_chemical_environment(self, atoms=None, pool: str = "mean",
                                 cutoff: float = None, **kwargs) -> np.ndarray:
        """Global pooling of per-atom **geometry-free** chemical environments.

        Builds the per-atom local chemical-environment descriptor (own species +
        neighbour-species composition within ``cutoff``; distances discarded; see
        :func:`chemical_environment`) and pools it over the structure. This is a
        richer gating feature than :meth:`get_chemistry` (plain composition)
        while still containing no geometry.

        Parameters
        ----------
        pool : {"mean", "sum", None}
            ``"mean"`` (default, size-intensive) or ``"sum"`` (extensive) pooling;
            ``None`` returns the per-atom array.
        cutoff : float, optional
            Neighbour cutoff; defaults to the model cutoff.
        """
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise ValueError("No atoms provided and none attached to the calculator.")
        per_atom = chemical_environment(
            atoms, self.element_map, cutoff or self.cutoff, **kwargs
        )
        if pool is None:
            return per_atom
        if pool == "mean":
            return per_atom.mean(axis=0)
        if pool == "sum":
            return per_atom.sum(axis=0)
        raise ValueError(f"pool must be 'mean', 'sum' or None, got {pool!r}")

    # -- descriptor access --------------------------------------------------
    def get_descriptor(self, atoms=None, kind: str = DESCRIPTOR) -> np.ndarray:
        """Return the per-atom descriptor array of shape ``(n_atoms, n_features)``.

        Parameters
        ----------
        atoms : ase.Atoms, optional
            Structure to evaluate. Defaults to the currently attached atoms.
        kind : str
            ``DESCRIPTOR`` (tanh read-out features, default) or
            ``DESCRIPTOR_LAYERS`` (low-level invariant features).
        """
        if kind not in self.descriptor_keys:
            raise ValueError(
                f"{kind!r} not requested; available: {self.descriptor_keys}"
            )
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise ValueError("No atoms provided and none attached to the calculator.")
        if kind not in self.results or self.calculation_required(atoms, [kind]):
            self.calculate(atoms, properties=[kind])
        return np.asarray(self.results[kind])[: len(atoms)]

    def get_structure_descriptor(self, atoms=None, kind: str = DESCRIPTOR) -> np.ndarray:
        """Per-structure descriptor: the sum of the per-atom descriptors."""
        return self.get_descriptor(atoms=atoms, kind=kind).sum(axis=0)

    # -- POPS prediction ----------------------------------------------------
    def get_pops_energy(self, atoms=None, return_std=True, return_bounds=True):
        """Evaluate the attached POPS posterior on the current structure."""
        if self.posterior is None:
            raise ValueError("No POPS posterior attached; call set_posterior().")
        d = self.get_structure_descriptor(atoms=atoms, kind=self.posterior.descriptor)
        return self.posterior.predict(
            d, return_std=return_std, return_bounds=return_bounds
        )

    def _pops_moe_descriptor(self):
        natoms = len(self.atoms)
        d = np.asarray(self.results[self.pops_moe.descriptor])[:natoms].sum(axis=0)
        return d, natoms

    def _apply_pops_moe(self):
        """Populate POPS-MoE results (mean/std/min/max) from the loaded POPSMoE."""
        d, natoms = self._pops_moe_descriptor()
        self.results["pops_expert"] = int(
            self.pops_moe.rho(d, natoms, self.temperature)[0].argmax()
        )
        mean, std, ymax, ymin = self.pops_moe.predict(
            d, natoms, temperature=self.temperature, return_std=True,
            return_bounds=True, bound_quantile=self.bound_quantile
        )
        self.results["pops_energy"] = float(mean)
        self.results["pops_energy_std"] = float(std)
        self.results["pops_energy_max"] = float(ymax)
        self.results["pops_energy_min"] = float(ymin)
        if self.apply_correction and self.pops_moe.is_correction:
            self.results["energy_grace"] = self.results["energy"]
            self.results["energy"] = self.results["energy"] + float(mean)
            self.results["free_energy"] = self.results["energy"]

    def pops_samples(self, atoms=None, n_samples: int = 512, total_energy: bool = False,
                     temperature: float = None, seed: int = 0,
                     bound_quantile: float = None) -> np.ndarray:
        """Full POPS sample of the energy correction (or total energy) for a structure.

        Requires an attached :class:`~tensorpotential.calculator.pops_moe.POPSMoE`.
        Returns ``n_samples`` correction values (``temperature`` and
        ``bound_quantile`` default to the calculator's); with ``total_energy=True``
        the GRACE energy is added.
        """
        if self.pops_moe is None:
            raise ValueError("No POPSMoE attached; pass pops_moe=... to the calculator.")
        if atoms is None:
            atoms = self.atoms
        if atoms is None or self.calculation_required(atoms, [self.pops_moe.descriptor]):
            self.calculate(atoms, properties=[self.pops_moe.descriptor])
        d, natoms = self._pops_moe_descriptor()
        T = self.temperature if temperature is None else temperature
        q = self.bound_quantile if bound_quantile is None else bound_quantile
        samples = self.pops_moe.sample(d, natoms, n_samples=n_samples,
                                       temperature=T, seed=seed, bound_quantile=q)
        if total_energy:
            base = self.results.get("energy_grace", self.results["energy"])
            samples = base + samples
        return samples

    def calculate(
        self,
        atoms=None,
        properties=("energy", "forces", "stress"),
        system_changes=all_changes,
    ):
        super().calculate(atoms, properties, system_changes)

        if self.pops_moe is not None:
            self._apply_pops_moe()
            return

        if self.posterior is None:
            return

        natoms = len(self.atoms)
        d = np.asarray(self.results[self._energy_descriptor_key()])[:natoms].sum(axis=0)

        # Route to an expert (MoE) or use the single global posterior.
        if isinstance(self.posterior, MoEPOPSPosterior):
            label = int(self.posterior.assign(self.get_chemistry())[0])
            self.results["pops_expert"] = label
            post = self.posterior.posteriors[label]
        else:
            post = self.posterior

        mean, std, ymax, ymin = post.predict(
            d, return_std=True, return_bounds=True
        )
        self.results["pops_energy"] = float(mean)
        self.results["pops_energy_std"] = float(std)
        self.results["pops_energy_max"] = float(ymax)
        self.results["pops_energy_min"] = float(ymin)

        pred = (mean,)

        if self.apply_correction and post.is_correction:
            self.results["energy_grace"] = self.results["energy"]
            self.results["energy"] = self.results["energy"] + float(pred[0])
            self.results["free_energy"] = self.results["energy"]

    # -- builder ------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        model_yaml: str,
        checkpoint: str,
        save_path: str,
        feature_kwargs: Optional[dict] = None,
        posterior: Optional[Any] = None,
        apply_correction: bool = False,
        jit_compile: bool = True,
        overwrite: bool = False,
        **calc_kwargs,
    ) -> "GraceDescriptorCalculator":
        """Build & save a descriptor model from a checkpoint, then return a calc.

        Parameters
        ----------
        model_yaml : str
            Path to the model instruction file (``model.yaml``).
        checkpoint : str
            Checkpoint prefix to load weights from.
        save_path : str
            Directory to write the (descriptor-enabled) saved model into. If it
            already exists and ``overwrite`` is False, it is reused as-is.
        feature_kwargs : dict, optional
            Keyword arguments forwarded to :class:`FeatureComputeFunction`.
        """
        # Imported lazily so descriptor *inference* never needs the training stack.
        from tensorpotential.tensorpot import TensorPotential
        from tensorpotential.instructions.base import load_instructions

        if overwrite or not os.path.isdir(save_path):
            instructions = load_instructions(model_yaml)
            tp = TensorPotential(
                instructions,
                model_compute_function=FeatureComputeFunction(**(feature_kwargs or {})),
                jit_compile=jit_compile,
            )
            tp.load_checkpoint(checkpoint_name=checkpoint, raise_errors=True)
            tp.save_model(exact_path=save_path)

        return cls(
            save_path,
            posterior=posterior,
            apply_correction=apply_correction,
            **calc_kwargs,
        )
