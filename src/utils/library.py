import csv
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import sympy as sp
import numpy as np
import utils.constants as Consts
from itertools import product

# Constants + config
p = Consts.PhysicalConstants() # physical constants
o = Consts.OtherConstants() # other constants

_REFERENCE_EXPONENTS = (1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0)
_REVISION_BLOCKS = {
    "A": (2.0, 5.0, 40.68, 54.24),
    "B": (22.5, 30.0, 40.68, 54.24),
    "C": (27.5, 30.0, 6.78, 37.29),
}
_PROFILE_SCALES = (
    "flux0", "ni0", "ni0", "E0", "Te0", "Te0", "Ti0", "Ti0", "flux0", "P0", "F0"
)


def _charge_exchange_feature(inputs):
    return inputs["n"] * inputs["E"].abs().pow(0.5) * inputs["P"].clamp_min(1e-32).pow(-0.5)


def load_revision_profiles(path_to_ml_data, block, include_test=False):
    if block not in _REVISION_BLOCKS:
        raise ValueError("The holdout block must be A, B, or C.")

    data_path = Path(path_to_ml_data)
    with np.load(data_path / "ccp_dataset.npz") as source:
        raw = source["profiles"]
    raw_pressure = raw[:, 0, 8]
    raw_frequency = raw[:, 0, 9]
    raw_order = np.lexsort((raw_frequency, raw_pressure))
    pressure = np.round(raw_pressure[raw_order], 6)
    frequency = np.round(raw_frequency[raw_order], 6)
    p_lo, p_hi, f_lo, f_hi = _REVISION_BLOCKS[block]
    test_mask = (
        (p_lo <= pressure) & (pressure <= p_hi)
        & (f_lo <= frequency) & (frequency <= f_hi)
    )
    test_ids = np.flatnonzero(test_mask)
    development_ids = np.flatnonzero(~test_mask)
    if len(test_ids) != 20 or len(development_ids) != 168:
        raise ValueError(f"Block {block} requires 20 test and 168 development discharges.")

    development_raw_ids = raw_order[development_ids]
    development_raw = raw[development_raw_ids]
    split_indices = np.load(data_path.parent / "split_indices.npy")[development_raw_ids]
    cols = np.arange(raw.shape[1])
    middle = raw.shape[1] // 2
    bulk = (
        (cols[None, :] > middle - 1 - split_indices[:, None])
        & (cols[None, :] < middle + split_indices[:, None])
    )
    n_ref = np.mean([
        np.mean(profile[mask]) if np.any(mask) else np.mean(profile)
        for profile, mask in zip(development_raw[..., 3], bulk)
    ])
    te_ref = np.mean([
        np.mean(profile[mask]) if np.any(mask) else np.mean(profile)
        for profile, mask in zip(development_raw[..., 6], bulk)
    ])
    scales = {
        "ni0": float(n_ref + o.delta),
        "ne0": float(n_ref + o.delta),
        "Te0": float(te_ref + o.delta),
        "Ti0": float(300 / p.K_eV),
        "E0": float(te_ref / 0.025 + o.delta),
        "flux0": float(n_ref * np.sqrt(p.q * te_ref / p.m_i) + o.delta),
        "P0": float(np.mean(raw_pressure[development_raw_ids])),
        "F0": float(np.mean(raw_frequency[development_raw_ids])),
    }
    rows = np.arange(len(pressure)) if include_test else development_ids
    with np.load(data_path / "mean_bulk_ccp_dataset.npz") as source:
        data = source["profiles"][rows]
    with np.load(data_path.parent / "scaling_consts.npz") as original_scales:
        if not (
            np.allclose(data[:, 0, 9] * original_scales["P0"], pressure[rows], rtol=0, atol=1e-6)
            and np.allclose(data[:, 0, 10] * original_scales["F0"], frequency[rows], rtol=0, atol=1e-6)
        ):
            raise ValueError("The prepared and raw pressure–frequency grids do not align.")
        data = data * np.array([float(original_scales[key]) / scales[key] for key in _PROFILE_SCALES])
    return {
        "data": data,
        "development_ids": development_ids,
        "test_ids": test_ids,
        "pressure": pressure,
        "frequency": frequency,
        "scales": scales,
    }


def score_revision_closures(run_dir, block, arm, tags, *, include_test=False):
    from utils.prune import StatPrune

    error_keys = {"adaptive": "validation_error", "full": "cv5_error"}
    if arm not in error_keys:
        raise ValueError("The comparison arm must be adaptive or full.")
    if isinstance(tags, str):
        raise ValueError("Pass the selected trial tags as a collection of tags.")
    tags = tuple(tags)
    if not tags or len(set(tags)) != len(tags):
        raise ValueError("Pass one or more distinct trial tags from summary_all.csv.")

    run_path = Path(run_dir)
    with (run_path / "ax_client_snapshot_after.json").open(encoding="utf-8") as snapshot:
        json.load(snapshot)
    with (run_path / "summary_all.csv").open(encoding="utf-8", newline="") as summary:
        rows = {row["tag"]: row for row in csv.DictReader(summary)}
    unknown = [tag for tag in tags if tag not in rows]
    if unknown:
        raise ValueError(f"Trial tags {unknown} are missing from {run_path / 'summary_all.csv'}.")

    data_path = Path(__file__).resolve().parents[2] / "data" / "rf" / "pic" / "ml_data"
    split = load_revision_profiles(data_path, block, include_test=include_test)
    development_ids = split["development_ids"]
    development_data = split["data"][development_ids] if include_test else split["data"]
    split["profile_ids"] = np.arange(len(split["pressure"])) if include_test else development_ids
    lib = Library(device=o.device, dtype=o.dtype)
    info, dev_inputs, dev_flux, roles = lib.make_flux_model(development_data)
    theta, symbols, exps = lib.create_library(info, dev_inputs)
    pruner = StatPrune(topk_remove=0, pruning_lmb=1e-6)
    theta, symbols, exps = pruner.keep_whitelist(info, theta, symbols, exps, roles)

    if include_test:
        _, score_inputs, flux_tensor, _ = lib.make_flux_model(split["data"])
        score_basis = lib.evaluate_frozen(info, dev_inputs, score_inputs, exps)
    else:
        score_basis, flux_tensor = theta, dev_flux
    flux = flux_tensor.detach().cpu().numpy()
    dev_flux = dev_flux.detach().cpu().numpy().astype(np.float64)
    dev_sst = np.sum((dev_flux - dev_flux.mean(axis=1, keepdims=True)) ** 2, axis=1)
    positive_sst = dev_sst[np.isfinite(dev_sst) & (dev_sst > 0)]
    sst_floor = float(max(np.quantile(positive_sst, 0.05), 1e-12)) if positive_sst.size else 1e-12
    dev_std = np.nanstd(dev_flux, axis=1)
    finite_dev_std = dev_std[np.isfinite(dev_std)]
    reference_std = np.median(finite_dev_std) if finite_dev_std.size else 0.0
    variance_gate = max(1e-10, 1e-3 * max(reference_std, 1e-12))
    target = flux.astype(np.float64)
    sst = np.nansum((target - np.nanmean(target, axis=1, keepdims=True)) ** 2, axis=1)
    denominator = np.maximum(sst, sst_floor)
    sst_floor_active = np.isfinite(sst) & (sst < sst_floor)
    variance_ok = np.nanstd(target, axis=1) > variance_gate

    results = []
    for tag in tags:
        terms = int(float(rows[tag]["nonzero_count"]))
        development_error = float(rows[tag][error_keys[arm]])
        with (run_path / tag / "metrics.json").open(encoding="utf-8") as source:
            metrics = json.load(source)
        if metrics["tag"] != tag or metrics["nonzero_count"] != terms:
            raise ValueError(f"Trial {tag} does not match its development summary.")
        if metrics["holdout_block"] != block or not np.array_equal(metrics["development_ids"], development_ids):
            raise ValueError(f"Trial {tag} does not match the frozen development partition.")
        if metrics["scales"] != split["scales"] or not np.isclose(
            metrics["sst_floor"], sst_floor, rtol=1e-10, atol=0
        ):
            raise ValueError(f"Trial {tag} does not match the frozen normalization.")

        columns = np.asarray(metrics["keep_cols"], dtype=int)
        weights = np.asarray(metrics["coef_q_orig"], dtype=float)
        if (
            columns.ndim != 1 or columns.size == 0 or columns[0] != 0
            or np.any(columns < 0) or np.any(columns >= len(exps))
            or columns.shape != weights.shape or not np.all(np.isfinite(weights))
        ):
            raise ValueError(f"Trial {tag} has incompatible saved basis columns or coefficients.")
        if metrics["feature_symbols"] != [str(symbols[index]) for index in columns]:
            raise ValueError(f"Trial {tag} does not match the frozen feature order.")
        column_indices = torch.as_tensor(columns, dtype=torch.long, device=o.device)
        basis = score_basis.index_select(2, column_indices)
        weights_tensor = torch.as_tensor(weights, dtype=o.dtype, device=o.device).view(-1, 1)
        prediction = (basis @ weights_tensor).squeeze(-1).detach().cpu().numpy()
        sse = np.sum((prediction.astype(np.float64) - target) ** 2, axis=1)
        valid = variance_ok & np.isfinite(sse) & np.isfinite(denominator) & (denominator > 0)
        unbounded = np.full(len(target), np.nan)
        unbounded[valid] = sse[valid] / denominator[valid]
        bounded = np.ones(len(target))
        bounded[valid] = unbounded[valid] / (1 + unbounded[valid])

        ids = {}
        for metric_key, result_key in (
            ("train_idx", "train_ids"), ("val_idx", "validation_ids"), ("gen_idx", "generalization_ids")
        ):
            indices = np.asarray(metrics.get(metric_key, []), dtype=int)
            if np.any(indices < 0) or np.any(indices >= len(development_ids)):
                raise ValueError(f"Trial {tag} contains indices outside the development partition.")
            ids[result_key] = development_ids[indices]
        results.append({
            **metrics,
            **ids,
            "tag": tag,
            "nonzero_count": terms,
            "development_error": development_error,
            "equation": metrics["equation"],
            "flux": flux,
            "prediction": prediction,
            "unbounded_error": unbounded,
            "bounded_error": bounded,
            "sst_floor": sst_floor,
            "sst_floor_active": sst_floor_active,
        })
    return split, results


def _outer_test_error_columns(discharges):
    return [
        f"outer_test_{error_kind}_error_d{discharge_id}_p{pressure:g}_f{frequency:g}"
        for error_kind in ("bounded", "unbounded")
        for discharge_id, pressure, frequency in discharges
    ]


def export_revision_holdout_errors(run_dir, block, arm, selected_tags):
    if isinstance(selected_tags, str):
        raise ValueError("Pass the selected trial tags as a collection of tags.")
    selected_tags = tuple(selected_tags)
    if not selected_tags:
        raise ValueError("Choose trial tags from the development results before exporting test scores.")

    run_path = Path(run_dir)
    summary_path = run_path / "summary_all.csv"
    test_path = run_path / "test_results.csv"
    original_summary = summary_path.read_bytes()
    original_test = test_path.read_bytes() if test_path.exists() else None
    with StringIO(original_summary.decode("utf-8"), newline="") as summary:
        reader = csv.DictReader(summary)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate column headers in {summary_path}.")
        rows = list(reader)

    fields = [field for field in fields if field != "test_error"] + ["test_error"]
    equation_tags = [row["tag"] for row in rows if (row["equation"] or "").strip()]
    missing = [tag for tag in selected_tags if tag not in equation_tags]
    if missing:
        raise ValueError(f"Selected tags {missing} have no saved equation in {summary_path}.")

    split, results = score_revision_closures(
        run_dir, block, arm, equation_tags, include_test=True,
    )
    by_tag = {result["tag"]: result for result in results}
    test_ids = split["test_ids"]
    test_rows = np.searchsorted(split["profile_ids"], test_ids)
    discharges = [
        (discharge_id, split["pressure"][discharge_id], split["frequency"][discharge_id])
        for discharge_id in test_ids
    ]
    error_columns = _outer_test_error_columns(discharges)

    with TemporaryDirectory(dir=run_path, prefix=".revision-export.") as temp_dir:
        staged_test = Path(temp_dir) / test_path.name
        staged_summary = Path(temp_dir) / summary_path.name
        mean_errors = {}
        with staged_test.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["tag", *error_columns])
            for result in results:
                bounded = result["bounded_error"][test_rows]
                unbounded = [
                    float(error) if np.isfinite(error) else ""
                    for error in result["unbounded_error"][test_rows]
                ]
                tag = result["tag"]
                mean_errors[tag] = float(np.mean(bounded))
                writer.writerow([tag, *bounded.tolist(), *unbounded])

        for row in rows:
            row["test_error"] = mean_errors[row["tag"]] if (row["equation"] or "").strip() else ""
        with staged_summary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        if summary_path.read_bytes() != original_summary:
            raise RuntimeError(f"{summary_path} changed while scoring. Rerun the export.")
        current_test = test_path.read_bytes() if test_path.exists() else None
        if current_test != original_test:
            raise RuntimeError(f"{test_path} changed while scoring. Rerun the export.")
        mode_source = test_path if original_test is not None else summary_path
        staged_test.chmod(mode_source.stat().st_mode & 0o777)
        staged_summary.chmod(summary_path.stat().st_mode & 0o777)
        staged_test.replace(test_path)
        staged_summary.replace(summary_path)

    return split, [by_tag[tag] for tag in selected_tags]


class Library:
    def __init__(self, device, dtype):
        self.device = device
        self.dtype = dtype

    def make_flux_model(self, loaded_data, verbose=False):
        # target
        fluxi = torch.tensor(loaded_data[..., 0], device=self.device, dtype=self.dtype)
        
        # spatial inputs
        ni = torch.tensor(loaded_data[..., 1], device=self.device, dtype=self.dtype)
        dni = torch.tensor(loaded_data[..., 2], device=self.device, dtype=self.dtype)
        E = torch.tensor(loaded_data[..., 3], device=self.device, dtype=self.dtype)
        Te = torch.tensor(loaded_data[..., 4], device=self.device, dtype=self.dtype)
        dTe = torch.tensor(loaded_data[..., 5], device=self.device, dtype=self.dtype)
        Ti = torch.tensor(loaded_data[..., 6], device=self.device, dtype=self.dtype)
        dTi = torch.tensor(loaded_data[..., 7], device=self.device, dtype=self.dtype)
        P = torch.tensor(loaded_data[..., 9], device=self.device, dtype=self.dtype)
        F = torch.tensor(loaded_data[..., 10], device=self.device, dtype=self.dtype)

        X = torch.stack([ni, dni, E, dTe, dTi, Te, Ti, P, F], dim=2)
        
        model_info = {
            "X": X,
            "var_names": ['n','dn','E','dT_e','dT_i','T_e','T_i','P','F'],
            "spatial":   [ True, True, True, True, True, True, True, False, False],
            "var_modes": ['rectified','signed','rectified','rectified','rectified','rectified','rectified','rectified','rectified'],
            "max_poly": 1,
            "max_inverse_power": 1,
            "max_total_order": 3,
            "exponent_increment": 0.5,
            "frac_allowed": [False, False, True, False, False, True, True, False, False],
            "exp_bounds": [(-1,1), (1,1), (0.5,1), (1,1), (1,1), (0.5,1), (0.5,1), (-1,1), (1,1)],
            "even_only_int": [False]*9,
            "verbose": verbose,
            "allow_const_fractional": True,
        }
        inputs_by_name = {"n": ni, "dn": dni, "E": E, "T_e": Te, "dT_e": dTe, "T_i": Ti, "dT_i": dTi, "P": P, "F": F}
        roles = {'n': 'state', 'dn': 'grad',
            'E': 'field',
            'dT_e': 'grad', 'dT_i': 'grad',
            'T_e': 'state','T_i': 'state',
            'P': 'param', 'F': 'param',
        }
        return model_info, inputs_by_name, fluxi, roles

    def create_library(self, model_info, tensors_by_name):
        feature_lib = FeatureLibrary(model_info['X'], 
                                    model_info['var_names'], 
                                    model_info['var_modes'], 
                                    model_info['spatial'],
                                    frac_allowed=model_info['frac_allowed'],
                                    even_only_int=model_info['even_only_int'],
                                    exp_bounds=model_info['exp_bounds'],
                                    device=self.device, dtype=self.dtype)

        Theta, syms, exps = feature_lib.full_monomial_basis(
            max_poly=model_info['max_poly'],
            max_inverse_power=model_info['max_inverse_power'],
            max_total_order=model_info['max_total_order'],
            exponent_increment=model_info['exponent_increment'],
            verbose=model_info['verbose'],
            allow_const_fractional=model_info['allow_const_fractional']
        )

        cx_tensor = _charge_exchange_feature(tensors_by_name)

        E_sym = sp.Symbol('E', commutative=False)
        n_sym = sp.Symbol('n', commutative=False)
        P_sym = sp.Symbol('P', commutative=False)
        cx_expr = E_sym**0.5 * n_sym * (1 / (P_sym**0.5))

        Theta = torch.cat([Theta, cx_tensor.unsqueeze(-1)], dim=2)
        syms.append(cx_expr)
        exps.append(list(_REFERENCE_EXPONENTS))
        return Theta, syms, exps

    def evaluate_frozen(self, flux_info, dev_inputs, score_inputs, exps):
        names = flux_info["var_names"]
        modes = flux_info["var_modes"]
        feature_lib = FeatureLibrary(
            flux_info["X"], names, modes, flux_info["spatial"], device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            medians = [torch.median(dev_inputs[name].abs().flatten()) for name in names]

        terms = []
        for exponents in exps:
            if tuple(exponents) == _REFERENCE_EXPONENTS:
                terms.append(_charge_exchange_feature(score_inputs))
                continue
            term = torch.ones_like(score_inputs["n"])
            for name, mode, exponent, median in zip(names, modes, exponents, medians):
                if abs(exponent) >= feature_lib.eps_rel:
                    term = term * feature_lib.power_op(score_inputs[name], exponent, mode, median=median)
            terms.append(term)
        return torch.stack(terms, dim=2)

    def region_flatten(self, Theta, mask, fluxi_p):
        M_local, N_local, d_local = Theta.shape

        if isinstance(mask, np.ndarray):
            assert mask.shape == (M_local, N_local), "mask shape must match Theta spatial shape"
            mask_t = torch.from_numpy(mask.astype(np.bool_)).to(self.device)
        else:
            mask_t = mask.to(self.device)
            assert mask_t.shape == (M_local, N_local), "mask tensor shape must match Theta spatial shape"

        rid_mat = torch.arange(M_local * N_local, device=self.device).reshape(M_local, N_local)
        rid_sel = rid_mat[mask_t]

        X_all = Theta.reshape(M_local * N_local, d_local)
        X_flat = X_all[rid_sel]

        y_all = fluxi_p.reshape(M_local * N_local)
        y_flat = y_all[rid_sel]

        sid_flat = (rid_sel // N_local).cpu().numpy().astype(np.int32)
        jid_flat = (rid_sel % N_local).cpu().numpy().astype(np.int32)

        return X_flat, y_flat, rid_sel, sid_flat, jid_flat
    
    def train_(self, Xb, yb, rid_tr, sid_tr, jid_tr, N):
        X_tr = Xb
        y_tr = yb.unsqueeze(-1) if yb.ndim == 1 else yb

        key = sid_tr.astype(np.int64) * N + jid_tr.astype(np.int64)
        order = np.argsort(key)
        X_tr, y_tr = X_tr[order], y_tr[order]
        sid_tr, jid_tr, rid_tr = sid_tr[order], jid_tr[order], rid_tr[order]

        unique, counts = np.unique(sid_tr, return_counts=True)
        inv_counts = {s: 1.0 / c for s, c in zip(unique, counts)}
        w_np = np.array([inv_counts[s] for s in sid_tr])
        w_tr = torch.tensor(w_np, device=o.device, dtype=o.dtype)

        lib_scaler = StandardizeLibrary()
        mu, sigma = lib_scaler.fit_weighted_lib_scaler(X_tr, w_tr)
        X_tr_std = lib_scaler.standardize_with(mu, sigma, X_tr)
        
        train_info = {
            "X" : X_tr_std,
            "y" : y_tr,
            "M" : len(np.unique(sid_tr)),
            "sid" : sid_tr,
            "jid" : jid_tr, 
            "rid" : rid_tr,
            "w_np" : w_np, 
            "w" : w_tr,
            "mu" : mu,
            "sigma" : sigma,
            "lib_scaler" : lib_scaler,
            "order" : order
        }
        return train_info

class StandardizeLibrary:
    def __init__(self):
        pass
    def fit_weighted_lib_scaler(self, X_train, w):
        w = w / w.sum()
        X1 = X_train[:, 1:] 
        mu = (w[:, None] * X1).sum(dim=0)
        var = (w[:, None] * (X1 - mu)**2).sum(dim=0)
        sigma = torch.sqrt(var).clamp_min(1e-32)
        return mu, sigma

    def standardize_with(self, mu, sigma, X):
        Z = X.clone()
        Z[:, 1:] = (X[:, 1:] - mu) / sigma
        return Z

    def backtransform_coefs(self, coef_std, mu, sigma):
        coef_orig = coef_std.clone()
        coef_orig[1:] = coef_std[1:] / sigma
        coef_orig[0]  = coef_std[0] - (mu * coef_orig[1:]).sum()
        return coef_orig

class FeatureLibrary:
    def __init__(self, U_stack, var_names, var_modes, spatial, 
                 frac_allowed=None, even_only_int=None, exp_bounds=None,
                 device=torch.device('cpu'), dtype=torch.float32):
        self.dtype = dtype
        self.device = device
        self.U_stack = U_stack
        self.var_names = var_names
        self.var_modes = var_modes
        self.spatial = spatial
        self.eps_rel = 1e-15
        self.eps_abs = 1e-32

        self.M, self.N, self.d = self.U_stack.shape
        
        self.frac_allowed = [False] * self.d if frac_allowed is None else list(frac_allowed)
        self.even_only_int = [False] * self.d if even_only_int is None else list(even_only_int)
        self.exp_bounds = exp_bounds

    def _is_int(self, e, tol=1e-12):
        e = float(e)
        return abs(e - round(e)) < tol

    def _is_derivative_name(self, name: str) -> bool:
        s = name.lower()
        if s.startswith('d'):
            return True
        tokens = ['grad', '_dx', '_dy', '_dz', 'd/dx', 'd/dy', 'd/dz']
        return any(tok in s for tok in tokens)

    def power_op(self, base, e, mode, median=None):
        if median is None:
            with torch.no_grad():
                median = torch.median(base.abs().flatten())
        eps = self.eps_abs + self.eps_rel * (median + 0.0)

        e = float(e)
        # integer exponent
        if self._is_int(e):
            k = int(round(e))
            if k == 0:
                return torch.ones_like(base)
            # zero-guard but preserve sign for negative k
            base_safe = torch.where(base.abs() < eps, torch.sign(base) * eps, base)
            return base_safe ** k

        # fractional exponent
        if mode == 'signed':
            return torch.sign(base) * (base.abs().clamp_min(eps) ** e)
        elif mode == 'rectified':
            return (base.clamp_min(0.0) + eps) ** e
        elif mode == 'abs':
            return (base.abs().clamp_min(eps)) ** e
        else:
            raise ValueError(f"Unknown mode {mode}")

    def _per_var_exponent_grid(self, max_poly, max_inverse_power, exponent_increment):
        grids = []

        for i in range(self.d):
            if self.exp_bounds is not None and self.exp_bounds[i] is not None:
                emin_i, emax_i = self.exp_bounds[i]
            else:
                emin_i, emax_i = -max_inverse_power, max_poly
            
            exps = {0.0}

            int_start = int(np.ceil(emin_i))
            int_stop = int(np.floor(emax_i))
            int_vals = list(range(int_start, int_stop+1))

            if self.even_only_int[i]:
                int_vals = [k for k in int_vals if (k % 2 == 0)]
            for k in int_vals:
                exps.add(float(k))

            if self.frac_allowed[i]:
                raw = np.arange(emin_i, emax_i + 1e-12, exponent_increment, dtype=float)
                for e in raw:
                    if abs(e - round(e)) < 1e-12:
                        continue
                    exps.add(float(np.round(e, 6)))

            grid_i = sorted(exps)
            grids.append(grid_i)
        return grids
    
    def full_monomial_basis(
        self, max_poly=3, max_inverse_power=2, max_total_order=None, 
        exponent_increment=1.0, verbose=False, allow_const_fractional=True):        
        if self.var_modes is None:
            self.var_modes = ['rectified'] * self.d

        if max_total_order is None:
            max_total_order = max_poly + max_inverse_power

        rtol, atol = 1e-3, 1e-6
        is_const = []
        for i in range(self.d):
            feat = self.U_stack[:, :, i]
            base = feat.flatten()[0]
            is_flat = torch.allclose(feat, base, rtol=rtol, atol=atol)
            is_const.append(bool(is_flat))

        per_var_grids = self._per_var_exponent_grid(max_poly, max_inverse_power, exponent_increment)

        candidate_terms = []
        candidate_symbols = []
        candidate_exponents = []
        skipped_terms = []
        flagged = False

        for exponents in product(*per_var_grids):#, repeat=self.d):
            # skip all-zero exponents
            if all(abs(e) < self.eps_rel for e in exponents):
                continue
            # restrict by total absolute order
            if sum(abs(e) for e in exponents) > max_total_order:
                continue
            # restrict constants to 0 or 1 exponents            
            if not allow_const_fractional:
                bad = any(is_const[i] and (abs(e) > self.eps_rel and abs(e-1.0) > self.eps_rel)
                        for i, e in enumerate(exponents))
                if bad:
                    continue

            uses_nonspatial = any((abs(e) > self.eps_rel) and (not self.spatial[i]) for i, e in enumerate(exponents))
            uses_spatial = any((abs(e) > self.eps_rel) and self.spatial[i] for i, e in enumerate(exponents))
            if uses_nonspatial and (not uses_spatial):
                continue

            # build numerical term
            term = torch.ones((self.M, self.N, 1), dtype=self.U_stack.dtype, device=self.device)

            # collect symbol factors
            sym_factors = []

            for i, e in enumerate(exponents):
                if abs(e) < self.eps_rel:
                    continue
                base = self.U_stack[:, :, i:i+1]
                factor = self.power_op(base, e, self.var_modes[i])
                term = term * factor

                name_i = self.var_names[i] if self.var_names and i < len(self.var_names) else f"U_{i}"
                var_sym = sp.Symbol(name_i, commutative=False)

                e_float = float(e)
                if abs(e_float) < self.eps_rel:
                    continue

                if e_float > 0.0:
                    # positive exponent
                    if self._is_int(e_float):
                        k = int(round(e_float))
                        if k == 0:
                            continue
                        elif k == 1:
                            sym_factor = var_sym
                        else:
                            sym_factor = var_sym ** k
                    else:
                        sym_factor = var_sym ** e_float
                else:
                    # negative exponent -> reciprocal form
                    e_pos = -e_float
                    if self._is_int(e_pos):
                        k = int(round(e_pos))
                        if k == 0:
                            continue
                        elif k == 1:
                            sym_factor = 1 / var_sym
                        else:
                            sym_factor = 1 / (var_sym ** k)
                    else:
                        sym_factor = 1 / (var_sym ** e_pos)

                is_deriv = self._is_derivative_name(name_i)
                sym_factors.append((is_deriv, i, sym_factor))

            if not torch.isfinite(term).all():
                flagged = True
                sym_term_fallback = sp.Integer(1)
                for _, _, f in sym_factors:
                    sym_term_fallback *= f
                skipped_terms.append(sym_term_fallback)
                continue

            sym_factors.sort(key=lambda t: (t[0], t[1]))
            sym_term = sp.Integer(1)
            for _, _, f in sym_factors:
                sym_term *= f

            candidate_terms.append(term)
            candidate_symbols.append(sym_term)
            candidate_exponents.append(exponents)
            
        # constant term
        constant_term = torch.ones((self.M, self.N, 1), dtype=self.U_stack.dtype, device=self.device)
        candidate_terms.insert(0, constant_term)
        candidate_symbols.insert(0, sp.sympify(1))
        candidate_exponents.insert(0, tuple([0] * self.d))

        Theta_U = torch.cat(candidate_terms, dim=2)

        if verbose:
            if flagged: print(f"\nInf or NaN detected in {skipped_terms}. \nConsider nondimensionalizing the data before the expansion step.\n")
            print(f"Shape of library: {Theta_U.shape} [M, N, d]")
            for idx, sym in enumerate(candidate_symbols):
                mn = Theta_U[:, :, idx].min().item()
                mx = Theta_U[:, :, idx].max().item()
                print(f"{idx} | {sym}: min={mn}, max={mx}")

        return Theta_U, candidate_symbols, candidate_exponents
