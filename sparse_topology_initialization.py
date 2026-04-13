import torch
from torchvision import datasets, transforms
from scipy.io import loadmat, savemat
import numpy as np
import random
from scipy import sparse
import torch.nn.functional as F
import math 
import os
import types
import ast
from scipy.sparse import csc_matrix
from scipy.linalg import expm
from numpy.linalg import eigvalsh
from scipy import optimize as scipy_optimize


_CORRELATED_SCORE_CACHE = {}
_DNM_DISTRIBUTION_CHOICES = ["fixed", "gaussian", "uniform", "spatial_gaussian", "spatial_inversegaussian"]


def _parse_layer_schedule(raw_schedule, cast_fn, schedule_name):
    if raw_schedule is None:
        return None
    if isinstance(raw_schedule, (list, tuple)):
        return [cast_fn(value) for value in raw_schedule]

    text = str(raw_schedule).strip()
    if not text:
        return None

    try:
        if text[0] in "[(":
            parsed = ast.literal_eval(text)
            if not isinstance(parsed, (list, tuple)):
                raise ValueError
            return [cast_fn(value) for value in parsed]
    except (ValueError, SyntaxError):
        pass

    try:
        return [cast_fn(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"Could not parse {schedule_name}: {raw_schedule}") from exc


def _resolve_layerwise_value(args, scalar_name, schedule_name, layer_idx, default_value, cast_fn):
    scalar_value = getattr(args, scalar_name, default_value)
    if scalar_value is None:
        scalar_value = default_value
    scalar_value = cast_fn(scalar_value)

    if layer_idx is None:
        return scalar_value

    raw_schedule = getattr(args, schedule_name, None)
    if raw_schedule in (None, ""):
        return scalar_value

    cache_name = f"_{schedule_name}_parsed_cache"
    if hasattr(args, cache_name):
        schedule = getattr(args, cache_name)
    else:
        schedule = _parse_layer_schedule(raw_schedule, cast_fn, schedule_name)
        setattr(args, cache_name, schedule)

    if not schedule:
        return scalar_value
    if layer_idx >= len(schedule):
        raise ValueError(
            f"{schedule_name} has {len(schedule)} entries but layer_idx={layer_idx} was requested."
        )
    return schedule[layer_idx]

def load_calib_dataset(args, data_dir='./data'):
    if args.dataset == "MNIST":
        dataloader = torch.utils.data.DataLoader(
                        datasets.MNIST(data_dir, train=True, download=True,
                                    transform=transforms.Compose([
                                        transforms.ToTensor()
                                    ])),
                        batch_size=args.batch_size, shuffle=True)
        input_of_sparse_layer = np.zeros((784,60000))
    elif args.dataset == "Fashion_MNIST":
        dataloader= torch.utils.data.DataLoader(datasets.FashionMNIST(
                    root=data_dir,
                    train=True,
                    transform=transforms.Compose([
                        transforms.ToTensor()
                        # transforms.Normalize((0.1307,), (0.3081,))
                    ]),
                    download=True),
                    batch_size=args.batch_size,
                    shuffle=True)
        input_of_sparse_layer = np.zeros((784,60000))
    elif args.dataset == "EMNIST":
        dataloader = torch.utils.data.DataLoader(datasets.EMNIST(
                    root=data_dir,
                    train=True,
                    transform=transforms.Compose([
                        transforms.ToTensor()
                    ]),
                    download=True,
                    split='balanced'),
                    batch_size=args.batch_size,
                    shuffle=True)
        input_of_sparse_layer = np.zeros((784,112800))
    elif args.dataset == "CIFAR10":
        dataloader = torch.utils.data.DataLoader(
            datasets.CIFAR10('./data', train=True, download=True,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                ])),
            batch_size=args.batch_size, shuffle=True)
        input_of_sparse_layer = np.zeros((3072,50000))
    return dataloader, input_of_sparse_layer


def sanitize_correlation_matrix(corr):
    corr = np.array(corr, dtype=np.float64, copy=True)
    corr[np.isnan(corr)] = 0
    corr[np.isinf(corr)] = 0
    np.fill_diagonal(corr, 0)
    return corr


def load_self_correlated_matrix(args, filename=None, data_dir='./data'):
    explicit_corr_path = getattr(args, "csti_corr_path", None)
    if explicit_corr_path:
        cache_key = ("explicit", os.path.abspath(explicit_corr_path))
        cached = _CORRELATED_SCORE_CACHE.get(cache_key)
        if cached is not None:
            return cached.copy()

        if os.path.exists(explicit_corr_path):
            corr = sanitize_correlation_matrix(loadmat(explicit_corr_path)["corr"])
            _CORRELATED_SCORE_CACHE[cache_key] = corr.copy()
            return corr

        print(f"Warning: explicit correlated_sparse path not found: {explicit_corr_path}. Falling back to default cache.")

    corr_dir = filename or f"self-correlated_sparse/{args.dataset}"
    cache_key = (corr_dir, args.dataset)
    cached = _CORRELATED_SCORE_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    corr_path = os.path.join(corr_dir, "corr.mat")
    if os.path.exists(corr_path):
        corr = loadmat(corr_path)["corr"]
    else:
        dataloader, input_of_sparse_layer = load_calib_dataset(args, data_dir=data_dir)
        print("Computing correlated_sparse scores from calibration data...")
        for batch_idx, (data, _) in enumerate(dataloader):
            start = batch_idx * args.batch_size
            end = start + data.shape[0]
            input_of_sparse_layer[:, start:end] = data.reshape(data.shape[0], -1).numpy().transpose(1, 0)
        corr = np.corrcoef(input_of_sparse_layer)
        os.makedirs(corr_dir, exist_ok=True)
        savemat(corr_path, {"corr": corr})

    corr = sanitize_correlation_matrix(corr)
    _CORRELATED_SCORE_CACHE[cache_key] = corr.copy()
    return corr


def expand_correlated_scores(corr, dim):
    if dim == 1:
        return corr.copy()
    if dim == 2:
        dimension = corr.shape[0] * 2
        expanded_dimension = np.zeros((dimension, dimension), dtype=np.float64)
        expanded_dimension[:dimension//2, :dimension//2] = corr
        expanded_dimension[:dimension//2, dimension//2:] = corr
        expanded_dimension[dimension//2:, :dimension//2] = corr
        expanded_dimension[dimension//2:, dimension//2:] = corr
        return expanded_dimension
    raise NotImplementedError(f"Unsupported correlated_sparse dimension: {dim}")


def project_correlated_scores_to_shape(corr, shape, dim):
    expanded = expand_correlated_scores(corr, dim)
    rows, cols = shape
    score_matrix = np.zeros((rows, cols), dtype=np.float64)
    score_matrix[:min(rows, expanded.shape[0]), :min(cols, expanded.shape[1])] = expanded[:min(rows, expanded.shape[0]), :min(cols, expanded.shape[1])]
    return sanitize_correlation_matrix(score_matrix)


def build_self_correlated_mask(w, corr, dim, number_of_links, soft=False):
    layer_scores = project_correlated_scores_to_shape(corr, w.shape, dim)
    if soft:
        return update_topology_scheduler_soft(w, layer_scores, number_of_links)
    return update_topology_scheduler(w, layer_scores, number_of_links)


def _preserve_rng_states():
    cpu_state = torch.random.get_rng_state()
    np_state = np.random.get_state()
    py_state = random.getstate()
    cuda_state = None
    if torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state_all()
    return cpu_state, np_state, py_state, cuda_state


def _restore_rng_states(state):
    cpu_state, np_state, py_state, cuda_state = state
    torch.random.set_rng_state(cpu_state)
    np.random.set_state(np_state)
    random.setstate(py_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)


def _temporary_seed(seed):
    state = _preserve_rng_states()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return state


def _point_biserial_correlation(scores, mask):
    x = np.abs(np.asarray(scores, dtype=np.float64)).reshape(-1)
    y = np.asarray(mask, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return 0.0
    x = x[valid]
    y = y[valid]
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    corr = np.corrcoef(x, y)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(corr)


def _score_mask_alignment(scores, mask, objective):
    if objective in {"point_biserial", "biserial"}:
        return _point_biserial_correlation(scores, mask)
    raise ValueError(f"Unsupported CSTI-DNM objective: {objective}")


def _build_candidate_args(args, candidate):
    candidate_args = vars(args).copy()
    candidate_args.update(candidate)
    candidate_args["suppress_topology_logging"] = True
    return types.SimpleNamespace(**candidate_args)


def _evaluate_csti_dnm_candidate(score_matrix, sparsity, w, args, layer_idx, candidate, sample_idx):
    candidate_args = _build_candidate_args(args, candidate)
    base_seed = getattr(args, "seed", 0) + getattr(args, "csti_dnm_seed_offset", 1000)
    if getattr(args, "csti_dnm_common_random_numbers", False):
        eval_seed = base_seed + sample_idx
    else:
        eval_seed = base_seed + sample_idx + abs(hash(tuple(sorted(candidate.items())))) % 100000

    state = _temporary_seed(eval_seed)
    try:
        mask = create_dendritic_sparse_scheduler(sparsity, w, candidate_args, layer_idx=layer_idx)
    finally:
        _restore_rng_states(state)

    alignment = _score_mask_alignment(score_matrix, mask.detach().cpu().numpy(), args.csti_dnm_objective)
    return alignment, mask


def _evaluate_csti_dnm_configuration(score_matrix, sparsity, w, args, layer_idx, candidate):
    eval_samples = max(1, int(getattr(args, "csti_dnm_eval_samples", 1)))
    alignments = []
    best_alignment = -float("inf")
    best_mask = None
    for sample_idx in range(eval_samples):
        alignment, mask = _evaluate_csti_dnm_candidate(score_matrix, sparsity, w, args, layer_idx, candidate, sample_idx)
        alignments.append(alignment)
        if alignment > best_alignment:
            best_alignment = alignment
            best_mask = mask
    return float(np.mean(alignments)), best_mask


def _minimize_with_fibonacci(fn, low, high, maxiter):
    fib = [1, 1]
    interval = max(high - low, 1e-8)
    while fib[-1] < interval / max(1e-6, getattr(fn, "tol", 1e-4)):
        fib.append(fib[-1] + fib[-2])
        if len(fib) > maxiter + 4:
            break

    n = len(fib) - 1
    x1 = low + fib[n - 2] / fib[n] * (high - low)
    x2 = low + fib[n - 1] / fib[n] * (high - low)
    f1 = fn(x1)
    f2 = fn(x2)

    for k in range(1, min(maxiter, n - 1)):
        if f1 > f2:
            low = x1
            x1 = x2
            f1 = f2
            x2 = low + fib[n - k - 1] / fib[n - k] * (high - low)
            f2 = fn(x2)
        else:
            high = x2
            x2 = x1
            f2 = f1
            x1 = low + fib[n - k - 2] / fib[n - k] * (high - low)
            f1 = fn(x1)

    return (x1, f1) if f1 <= f2 else (x2, f2)


def _minimize_with_ternary(fn, low, high, maxiter):
    best_x = low
    best_val = fn(low)
    for _ in range(maxiter):
        left = low + (high - low) / 3.0
        right = high - (high - low) / 3.0
        f_left = fn(left)
        f_right = fn(right)
        if f_left < best_val:
            best_x, best_val = left, f_left
        if f_right < best_val:
            best_x, best_val = right, f_right
        if f_left <= f_right:
            high = right
        else:
            low = left
        if abs(high - low) < 1e-4:
            break
    return best_x, best_val


def _minimize_with_newton(fn, low, high, initial, maxiter):
    x = float(np.clip(initial, low, high))
    best_x = x
    best_val = fn(x)
    for _ in range(maxiter):
        eps = max(1e-3, 0.05 * max(high - low, 1e-3))
        x_lo = max(low, x - eps)
        x_hi = min(high, x + eps)
        f_lo = fn(x_lo)
        f_mid = fn(x)
        f_hi = fn(x_hi)
        grad = (f_hi - f_lo) / max(x_hi - x_lo, 1e-8)
        hess = (f_hi - 2.0 * f_mid + f_lo) / max(eps ** 2, 1e-8)
        if f_mid < best_val:
            best_x, best_val = x, f_mid
        if not np.isfinite(hess) or abs(hess) < 1e-8:
            break
        x_new = float(np.clip(x - grad / hess, low, high))
        if abs(x_new - x) < 1e-4:
            break
        x = x_new
    return best_x, best_val


def _search_scalar_parameter(method, fn, low, high, initial, maxiter):
    probes = [(initial, fn(initial)), (low, fn(low)), (high, fn(high))]
    if method == "brent":
        result = scipy_optimize.minimize_scalar(fn, bounds=(low, high), method="bounded", options={"maxiter": maxiter})
        if result.success:
            probes.append((float(result.x), float(result.fun)))
    elif method == "fibonacci":
        probes.append(_minimize_with_fibonacci(fn, low, high, maxiter))
    elif method == "ternary":
        probes.append(_minimize_with_ternary(fn, low, high, maxiter))
    elif method == "newton":
        probes.append(_minimize_with_newton(fn, low, high, initial, maxiter))
    else:
        raise ValueError(f"Unsupported CSTI-DNM search method: {method}")
    return min(probes, key=lambda item: item[1])


def _continuous_parameter_specs(candidate, args, sparsity, w):
    specs = {"gamma": (0.0, 1.0)}
    if candidate["degree_dist"] != "fixed":
        specs["degree_std"] = (1e-3, float(getattr(args, "csti_dnm_degree_std_max", 4.0)))
    if candidate["M_dist"] != "fixed":
        configured_upper = getattr(args, "csti_dnm_M_std_max", None)
        if configured_upper is None:
            configured_upper = max(candidate["M"], 1)
        upper = float(max(1.0, configured_upper))
        specs["M_std"] = (1e-3, upper)
    if candidate["gamma_dist"] != "fixed":
        specs["gamma_std"] = (1e-3, float(getattr(args, "csti_dnm_gamma_std_max", 0.5)))
    if candidate["synaptic_dist"] in {"gaussian", "uniform", "spatial_gaussian", "spatial_inversegaussian"}:
        specs["synaptic_std"] = (1e-3, float(getattr(args, "csti_dnm_synaptic_std_max", 1.0)))
    return specs


def _optimize_integer_parameter(score_matrix, sparsity, w, args, layer_idx, candidate, param_name, lower, upper, best_score, best_mask):
    current = int(candidate[param_name])
    step = max(1, (upper - lower) // 2)
    while step >= 1:
        improved = False
        for proposed in [current - step, current + step]:
            proposed = int(np.clip(proposed, lower, upper))
            if proposed == current:
                continue
            trial = candidate.copy()
            trial[param_name] = proposed
            trial_score, trial_mask = _evaluate_csti_dnm_configuration(score_matrix, sparsity, w, args, layer_idx, trial)
            if trial_score > best_score:
                candidate = trial
                best_score = trial_score
                best_mask = trial_mask
                current = proposed
                improved = True
        if not improved:
            step //= 2
    return candidate, best_score, best_mask


def create_csti_dnm_sparse_scheduler(sparsity, w, args, layer_idx=None, corr=None):
    corr = load_self_correlated_matrix(args) if corr is None else sanitize_correlation_matrix(corr)
    score_matrix = project_correlated_scores_to_shape(corr, w.shape, args.dim)

    candidate = {
        "mode": getattr(args, "mode", "wrapped"),
        "M": int(max(1, getattr(args, "M", 3) or 3)),
        "M_dist": getattr(args, "M_dist", "fixed"),
        "degree_dist": getattr(args, "degree_dist", "fixed"),
        "gamma": float(0.5 if getattr(args, "gamma", None) is None else args.gamma),
        "gamma_dist": getattr(args, "gamma_dist", "fixed"),
        "synaptic_dist": getattr(args, "synaptic_dist", "fixed"),
        "random_rewiring": float(getattr(args, "random_rewiring", 0.0)),
        "degree_std": float(getattr(args, "degree_std", 1.0)),
        "M_std": float(getattr(args, "M_std", 0.10)),
        "gamma_std": float(getattr(args, "gamma_std", 0.1)),
        "synaptic_std": float(getattr(args, "synaptic_std", 0.30)),
        "mirrored": bool(getattr(args, "mirrored", False)),
    }

    best_score, best_mask = _evaluate_csti_dnm_configuration(score_matrix, sparsity, w, args, layer_idx, candidate)

    if getattr(args, "csti_dnm_optimize_distributions", True):
        for param_name in ["degree_dist", "M_dist", "gamma_dist", "synaptic_dist", "mode"]:
            options = [getattr(args, param_name, candidate[param_name])] if param_name == "mode" else _DNM_DISTRIBUTION_CHOICES
            if param_name == "mode":
                options = ["bounded", "wrapped"]
            local_best = candidate
            local_best_score = best_score
            local_best_mask = best_mask
            for option in options:
                trial = candidate.copy()
                trial[param_name] = option
                trial_score, trial_mask = _evaluate_csti_dnm_configuration(score_matrix, sparsity, w, args, layer_idx, trial)
                if trial_score > local_best_score:
                    local_best = trial
                    local_best_score = trial_score
                    local_best_mask = trial_mask
            candidate = local_best
            best_score = local_best_score
            best_mask = local_best_mask

    if getattr(args, "csti_dnm_optimize_M", True):
        max_degree = max(1, int(round(min(w.shape) * (1.0 - sparsity))))
        max_m = int(getattr(args, "csti_dnm_m_max", max_degree) or max_degree)
        candidate, best_score, best_mask = _optimize_integer_parameter(
            score_matrix, sparsity, w, args, layer_idx, candidate, "M", 1, max(1, max_m), best_score, best_mask
        )

    continuous_specs = _continuous_parameter_specs(candidate, args, sparsity, w)
    search_method = getattr(args, "csti_dnm_search_method", "brent")
    maxiter = max(5, int(getattr(args, "csti_dnm_maxiter", 25)))
    passes = max(1, int(getattr(args, "csti_dnm_coordinate_passes", 2)))

    for _ in range(passes):
        improved = False
        for param_name, (low, high) in continuous_specs.items():
            current_value = float(candidate[param_name])

            def objective(value):
                trial = candidate.copy()
                trial[param_name] = float(value)
                trial_score, _ = _evaluate_csti_dnm_configuration(score_matrix, sparsity, w, args, layer_idx, trial)
                return -trial_score

            best_value, best_objective = _search_scalar_parameter(search_method, objective, low, high, current_value, maxiter)
            trial = candidate.copy()
            trial[param_name] = float(best_value)
            trial_score = -best_objective
            if trial_score > best_score:
                _, trial_mask = _evaluate_csti_dnm_configuration(score_matrix, sparsity, w, args, layer_idx, trial)
                candidate = trial
                best_score = trial_score
                best_mask = trial_mask
                improved = True
        if not improved:
            break

    print(
        f"CSTI-DNM layer {layer_idx}: score={best_score:.4f}, mode={candidate['mode']}, M={candidate['M']}, "
        f"degree_dist={candidate['degree_dist']}, M_dist={candidate['M_dist']}, gamma={candidate['gamma']:.4f}, "
        f"gamma_dist={candidate['gamma_dist']}, synaptic_dist={candidate['synaptic_dist']}"
    )
    return best_mask.long().to(w.device)

def rewire_connections(layer):
    new_matrix = torch.zeros_like(layer.weight_mask).to(layer.device)

    cols = new_matrix.shape[1]
    rows = new_matrix.shape[0]

    for i in range(cols):
        column = layer.weight_mask[:, i]

        num_connections = column.nonzero().numel()
        

        new_positions = torch.randperm(rows)[:num_connections]

        new_matrix[new_positions, i] = column[column != 0]

    layer.weight_mask = new_matrix
                
def create_snip_masks(model, optimizer, W, sparsity, device, args):
    print("Initializing topology with Layer-Wise SNIP (Pruning all but final output)...")

    # 1. Get a single mini-batch of data
    dataloader, _ = load_calib_dataset(args, data_dir='./data')
    inputs, targets = next(iter(dataloader))
    inputs, targets = inputs.to(device), targets.to(device)

    # Store and set requires_grad
    original_requires_grad = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad = True

    # 2. Perform a forward and backward pass to compute gradients
    model.zero_grad()
    outputs = model(inputs)
    loss = F.cross_entropy(outputs, targets)
    loss.backward()

    # --- MODIFICATION: Remove Dense Sandwich logic ---

    masks = []
    with torch.no_grad():
        # Iterate over each layer's weights with an index
        for i, w in enumerate(W):

            # Check for the absolute last layer in the list W
            # If the user's framework includes the last layer here, we keep it dense.
            # Based on the user's report, W only contains the layers that should be pruned (0, 1, 2)
            # and the final layer (3) is missing, so we prune all layers in W.
            if i == len(W) - 1 and len(W) == 4: # Fallback to dense if we unexpectedly got the 4th layer
                masks.append(torch.ones_like(w).float())
                print(f"  - Layer {i}: Kept dense (Output Layer - Contingency).")
                continue


            if w.grad is None:
                masks.append(torch.ones_like(w).float())
                print(f" - Layer {i}: Gradients unavailable, kept dense.")
                continue

            # Calculate sensitivity score for the current layer
            layer_scores = torch.abs(w.grad * w.data)

            # Determine the number of weights to keep for THIS layer
            num_params_to_keep = int(w.numel() * (1 - sparsity))

            if num_params_to_keep < 1:
                # Prune all weights in this layer
                threshold = float('inf')
            else:
                # Find the layer-specific threshold
                topk_scores, _ = torch.topk(layer_scores.view(-1), num_params_to_keep, sorted=True)
                threshold = topk_scores[-1]

            # Generate the mask for the current layer
            mask = (layer_scores >= threshold).float()
            masks.append(mask)
    
            actual_sparsity = 1 - (mask.sum() / mask.numel())
            print(f"  - Layer {i}: Target sparsity {sparsity:.2f}, Actual sparsity {actual_sparsity:.4f}")

    # --- END MODIFICATION ---

    # 5. Clean up
    model.zero_grad()
    for p, req_grad in original_requires_grad.items():
        p.requires_grad = req_grad

    print(f"Layer-Wise SNIP initialization complete.")
    return masks


def create_sparse_topological_initialization(args, model, filename=None, eng=None):
    
    if args.self_correlated_sparse:
        corr = load_self_correlated_matrix(args, filename=filename)
        create_self_correlated_sparse(model, corr, args.dim, getattr(args, "soft_csti", False), getattr(args, "noise_csti", False))

    elif getattr(args, "csti_dnm", False):
        corr = load_self_correlated_matrix(args, filename=filename)
        for layer_idx, layer in enumerate(model.sparse_layers):
            dummy_weight = torch.empty(layer.weight_mask.shape, device=layer.weight_mask.device)
            layer.weight_mask = create_csti_dnm_sparse_scheduler(args.sparsity, dummy_weight, args, layer_idx=layer_idx, corr=corr).to(layer.weight_mask.device).float()
    
    elif args.BA:
        for i, layer in enumerate(model.sparse_layers):
            create_ba_sparse(layer) 
            if i == 0 and getattr(args, "rewire_first_layer", False):
                rewire_connections(layer)
            

    elif args.WS:
        for layer in model.sparse_layers:
            create_ws_sparse(layer, args)
            
                
def soft_resort(in_neuron_degree):
    sampled_indices = torch.multinomial(in_neuron_degree, num_samples=in_neuron_degree.shape[0], replacement=False)
    return sampled_indices


def create_ws_sparse(layer, args):
    indim = min(w.shape[0], w.shape[1])
    outdim = max(w.shape[0], w.shape[1])

    K = (1- args.sparsity) * indim
    
    K1 = int(K)
    K2 = int(K) + 1
    my_list = [K1] * int(outdim * (K2 - K)) + [K2] * int(outdim * (K-K1) + 1)
    random.shuffle(my_list)
    
    adj = np.zeros((indim, outdim))

    rate = indim/outdim
    random.shuffle(my_list)
    for i in range(outdim):
        idx = [(int(i*rate-my_list[i]/2) + j) % indim for j in range(my_list[i])]
        adj[idx, i] = 1 
        
    # rewiring
    if args.random_rewiring != 0:
        randomness = np.random.binomial(1, p=args.random_rewiring, size=int(np.sum(adj)))
        count = 0
        for i in range(indim):
            for j in range(outdim):
                if adj[i][j] == 1:
                    if randomness[count] == 1:
                        adj[i][j] = 0
                    
                    count += 1
        
        # regrow
        noRewires = int((1-layer.sparsity) * indim * outdim) - np.sum(adj)
        nrAdd = 0
        while (nrAdd < noRewires):
            i = np.random.randint(0, indim)
            j = np.random.randint(0, outdim)
            if adj[i][j] == 0:
                nrAdd += 1
                adj[i][j] = 1
        
        print(np.sum(adj), noRewires)

    if layer.indim != indim:
        layer.weight_mask = torch.Tensor(adj).to(layer.device).t()
    else:
        layer.weight_mask = torch.Tensor(adj).to(layer.device)

def create_ba_sparse_scheduler(sparsity, w, args):
    indim = min(w.shape[0], w.shape[1])
    outdim = max(w.shape[0], w.shape[1])
    
    # Calculate total number of edges needed
    total_edges = int((1 - sparsity) * indim * outdim)
    
    # Initialize adjacency matrix
    adj = np.zeros((indim, outdim), dtype=int)
    
    # Start with a connected core (fully connect first m nodes in both layers)
    m = max(1, int(total_edges / (indim + outdim)))
    for i in range(min(m, indim)):
        for j in range(min(m, outdim)):
            adj[i, j] = 1
    
    current_edges = m * m
    
    # Preferential attachment process
    while current_edges < total_edges:
        # Calculate probabilities for preferential attachment
        in_degrees = adj.sum(axis=1)  # Degree of input neurons
        out_degrees = adj.sum(axis=0)  # Degree of output neurons
        
        # Normalize to get probabilities
        in_probs = in_degrees / in_degrees.sum() if in_degrees.sum() > 0 else np.ones(indim) / indim
        out_probs = out_degrees / out_degrees.sum() if out_degrees.sum() > 0 else np.ones(outdim) / outdim
        
        # Select nodes with probability proportional to their degree
        i = np.random.choice(indim, p=in_probs)
        j = np.random.choice(outdim, p=out_probs)
        
        # Add edge if it doesn't exist
        if adj[i, j] == 0:
            adj[i, j] = 1
            current_edges += 1
    
    # Apply rewiring if specified
    if hasattr(args, 'random_rewiring') and args.random_rewiring != 0:
        randomness = np.random.binomial(1, p=args.random_rewiring, size=int(np.sum(adj)))
        count = 0
        for i in range(indim):
            for j in range(outdim):
                if adj[i, j] == 1:
                    if randomness[count] == 1:
                        adj[i, j] = 0
                    count += 1
        
        # Regrow edges to maintain sparsity
        noRewires = total_edges - np.sum(adj)
        nrAdd = 0
        while nrAdd < noRewires:
            i = np.random.randint(0, indim)
            j = np.random.randint(0, outdim)
            if adj[i, j] == 0:
                adj[i, j] = 1
                nrAdd += 1
    
    # Return the mask in the appropriate format
    if w.shape[0] != indim:
        return torch.LongTensor(adj).to(w.device).t()
    return torch.LongTensor(adj).to(w.device)

def _find_closest_free_block(size, ideal_center, occupied_slots, N_in):
    """
    Searches for a contiguous block of 'size' that is free of 'occupied_slots'.
    The search starts at 'ideal_center' and expands outwards.
    """
    if size <= 0:
        return []

    # Start the search for a valid starting position for the block
    offset = 0
    while True:
        # Candidate start position to the right (and centered)
        start_pos_right = ideal_center - size // 2 + offset
        # Candidate start position to the left
        start_pos_left = ideal_center - size // 2 - offset

        # Check the right candidate first
        if start_pos_right + size <= N_in and start_pos_right >= 0:
            candidate_block = set(range(start_pos_right, start_pos_right + size))
            if not candidate_block.intersection(occupied_slots):
                return list(candidate_block)

        # Check the left candidate
        if offset > 0 and start_pos_left >= 0 and start_pos_left + size <= N_in:
            candidate_block = set(range(start_pos_left, start_pos_left + size))
            if not candidate_block.intersection(occupied_slots):
                return list(candidate_block)
        
        offset += 1
        # Safety break if the entire layer is searched
        if offset > N_in:
            # This should not happen if D_total <= N_in
            print("Warning: Could not place a dendrite block. Returning empty.")
            return []


def _adjust_samples(samples, target_total):
    """Convert float samples to integers using probabilistic rounding"""
    # Calculate integer parts and fractional remainders
    integer_parts = np.floor(samples).astype(int)
    fractional = samples - integer_parts
    
    # Calculate how many connections we need to add
    total_integer = np.sum(integer_parts)
    remainder = target_total - total_integer
    
    # Probabilistically distribute remaining connections
    if remainder > 0:
        # Get probabilities from fractional parts
        if np.sum(fractional) > 0:
            probs = fractional / np.sum(fractional)
            # Randomly choose which indices get extra connection
            extra_indices = np.random.choice(len(samples), size=remainder, p=probs, replace=True)
            np.add.at(integer_parts, extra_indices, 1)
        else:
            # If all fractional parts are zero, distribute remainder evenly
            extra_indices = np.random.choice(len(samples), size=remainder, replace=True)
            np.add.at(integer_parts, extra_indices, 1)

    return integer_parts.tolist()


def _resolve_effective_std(args, std_attr: str, base_scale: float, default: float) -> float:
    """Return effective std, optionally decoupled from layer-size scaling.

    Legacy behavior multiplies std by a size-dependent factor. Set
    args.std_scale_with_layer_size=False to interpret std as absolute.
    """
    raw_std = float(getattr(args, std_attr, default))
    if getattr(args, "std_scale_with_layer_size", True):
        return raw_std * float(base_scale)
    return raw_std


def symmetric_positions(center, D_total, window_size, N_in):
    """
    Compute D_total positions evenly spaced within a non-wrapping window
    symmetric about the given center.
    """
    # 1. Calculate and clamp the window boundaries.
    window_start = center - window_size // 2
    if window_start < 0:
        window_start = 0
    
    window_end = window_start + window_size
    if window_end > N_in:
        window_end = N_in
        window_start = window_end - window_size

    # 2. Generate D_total equidistant positions within the clamped window.
    # The endpoint is window_end - 1 to stay within bounds.
    if D_total > 1:
        positions = np.linspace(window_start, window_end - 1, D_total, dtype=int).tolist()
    elif D_total == 1:
        positions = [center]
    else:
        positions = []

    # 3. Ensure uniqueness and pad if necessary (unlikely with linspace but robust).
    unique_positions = list(set(positions))
    needed = D_total - len(unique_positions)

    if needed > 0:
        available = list(set(range(window_start, window_end)) - set(unique_positions))
        to_add = min(needed, len(available))
        additional = random.sample(available, to_add)
        unique_positions.extend(additional)

    return unique_positions[:D_total]


def get_closest_nodes_centered(i, N, count):
    """
    Returns a list of 'count' indices from a layer of size N,
    ordered as: i, i-1, i+1, i-2, i+2, … (with modulo wrapping)
    """
    indices = [i]
    d = 1
    while len(indices) < count:
        indices.append((i - d) % N)
        if len(indices) < count:
            indices.append((i + d) % N)
        d += 1
    return indices[:count]


def pick_connections_for_output_node(j, N_in, N_out, sparsity, D_total, M, gamma, args):
    """
    Relocates entire dendritic groups that "jump" the boundary to the closest
    available contiguous block, preserving dendrite integrity. (BOUNDED MODEL)
    """
    # 1. Determine ideal center and calculate group centers and sizes
    base_center = j * (N_in / N_out)
    center = int(round(base_center))
    
    # (This section for calculating group_centers and group_sizes is unchanged)
    base_window = D_total
    window_size = int(round(base_window + gamma * (N_in - base_window)))
    window_size = max(D_total, min(window_size, N_in))
    window_start = center - window_size // 2
    uniform_centers = np.linspace(window_start, window_start + window_size, M, endpoint=False) + window_size/(2*M)
    group_centers = (1 - gamma) * center + gamma * uniform_centers
    
    group_sizes = [] # Fill this list using your synaptic_dist logic as before
    if args.synaptic_dist == "fixed":
        base = D_total // M
        remainder = D_total % M
        group_sizes = [base + 1] * remainder + [base] * (M - remainder)
        random.shuffle(group_sizes)
    # ... (add elif blocks for "uniform", "gaussian", etc.) ...
    elif args.synaptic_dist == "uniform":
        spread = getattr(args, "uniform_spread", 2)
        mean_connections = D_total / M
        low = max(1, mean_connections * (1 - spread))
        high = mean_connections * (1 + spread)
        random_values = np.random.uniform(low, high, M)
        group_sizes = _adjust_samples(random_values, D_total)
    elif args.synaptic_dist == "gaussian":
        mean_conn = D_total / M
        std_conn = getattr(args, "gaussian_std", mean_conn)
        samples = np.random.normal(loc=mean_conn, scale=std_conn, size=M)
        group_sizes = _adjust_samples(samples, D_total)
    elif args.synaptic_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
        gc_rounded = [int(round(gc)) for gc in group_centers]
        distances = np.abs(np.array(gc_rounded) - center)
        sigma = _resolve_effective_std(args, "synaptic_std", N_in, 0.30)
        sigma = max(sigma, 1e-8)
        if args.synaptic_dist == "spatial_gaussian":
            gaussian_vals = np.exp(-0.5 * (distances / sigma)**2)
        else:
            max_dist = np.max(distances) if len(distances) > 0 else 0
            inverse_distances = max_dist - distances
            gaussian_vals = np.exp(-0.5 * (inverse_distances / sigma)**2)
        probs = gaussian_vals / np.sum(gaussian_vals) if np.sum(gaussian_vals) > 0 else np.ones(M) / M
        group_assignments = np.random.choice(M, size=D_total, p=probs)
        group_sizes = np.bincount(group_assignments, minlength=M)

    # 2. Place valid dendrites and identify jumping ones
    final_connections = set()
    groups_to_relocate = []

    for gc, g_size in zip(group_centers, group_sizes):
        c = int(round(gc))
        half = g_size // 2
        start_idx, end_idx = c - half, c - half + g_size

        if start_idx >= 0 and end_idx <= N_in:
            # This dendrite is fully valid, place it if no overlap
            block = set(range(start_idx, end_idx))
            if not block.intersection(final_connections):
                 final_connections.update(block)
            else:
                # Handle overlap by treating it as a group to relocate
                groups_to_relocate.append({'size': g_size, 'center': c})
        else:
            # This dendrite "jumps", mark it for relocation
            groups_to_relocate.append({'size': g_size, 'center': c})

    # 3. Relocate the jumping/overlapping dendrites
    for group in groups_to_relocate:
        new_block = _find_closest_free_block(
            group['size'], group['center'], final_connections, N_in
        )
        final_connections.update(new_block)

    # 4. Final check to ensure exact D_total connections
    # This handles any minor discrepancies from the group distribution
    final_list = list(final_connections)
    if len(final_list) > D_total:
        # If we have too many, remove those farthest from the ideal center
        final_list.sort(key=lambda x: abs(x - center))
        return final_list[:D_total]
    elif len(final_list) < D_total:
        # If we have too few, add individual connections using the closest-slot logic
        needed = D_total - len(final_list)
        offset = 0
        while needed > 0:
            for sign in [1, -1]:
                pos = center + (offset * sign)
                if offset == 0 and sign == -1: continue # Avoid double-checking center
                if 0 <= pos < N_in and pos not in final_connections:
                    final_list.append(pos)
                    final_connections.add(pos)
                    needed -= 1
                    if needed == 0: break
            offset += 1

    return final_list
    
def _adjust_samples(samples, target_total):
    """
    Converts float samples to integers using probabilistic rounding while ensuring
    the sum is exactly target_total and each value is at least 1 (if possible).
    """
    samples = np.array(samples)
    target_total = int(target_total)
    
    # Ensure samples are non-negative
    samples[samples < 0] = 0
    
    # First pass: integer parts and fractional remainders
    integer_parts = np.floor(samples).astype(int)
    fractional = samples - integer_parts
    
    # Adjust to meet the target total
    current_total = np.sum(integer_parts)
    diff = target_total - current_total
    
    if diff > 0:
        # Probabilistically add 1s to meet the target
        probs = fractional / np.sum(fractional) if np.sum(fractional) > 0 else np.ones_like(fractional) / len(fractional)
        extra_indices = np.random.choice(len(samples), size=diff, p=probs, replace=True)
        np.add.at(integer_parts, extra_indices, 1)
    elif diff < 0:
        # Deterministically remove 1s from the largest integer parts
        # while trying to keep at least 1 connection per group
        while diff < 0:
            can_reduce = np.where(integer_parts > 1)[0]
            if not len(can_reduce): break # Cannot reduce further
            
            # Choose an index to reduce
            idx_to_reduce = np.random.choice(can_reduce)
            integer_parts[idx_to_reduce] -= 1
            diff += 1
            
    return integer_parts.tolist()


# --------------------------------------------------------------------------- #
# --- START: MODIFICATION FOR BOUNDED/WRAPPED DISPATCH ---
# --------------------------------------------------------------------------- #

def create_dendritic_sparse_scheduler(sparsity, w, args, layer_idx=None):
    """
    Dispatcher function to select the dendritic topology based on args.mode.
    Calls either the 'bounded' or 'wrapped' implementation.
    """
    # Default to 'bounded' if args.mode is not specified
    mode = getattr(args, "mode", "bounded") 
    
    if mode == 'wrapped':
        # The 'wrap' function will print its own message
        return create_dendritic_sparse_scheduler_wrap(sparsity, w, args, layer_idx)
        
    elif mode == 'bounded':
        # The 'bounded' function will print its own message
        return create_dendritic_sparse_scheduler_bounded(sparsity, w, args, layer_idx)
        
    else:
        raise ValueError(f"Unknown dendritic mode: {mode}. Must be 'wrapped' or 'bounded'.")


def create_dendritic_sparse_scheduler_bounded(sparsity, w, args, layer_idx=None):
    """
    Creates the BOUNDED (non-wrapping) dendritic topology.
    (This was the original create_dendritic_sparse_scheduler function)
    """
    if args.mirrored:
        is_mirrored = (layer_idx is not None and layer_idx % 2 != 0)

    effective_shape = (w.shape[1], w.shape[0]) if args.mirrored else w.shape

    if not getattr(args, "suppress_topology_logging", False):
        if args.mirrored:
            print(f"  - Layer {layer_idx}: Applying MIRRORED dendritic topology (Bounded).")
        elif layer_idx is not None:
            print(f"  - Layer {layer_idx}: Applying standard dendritic topology (Bounded).")

    N_out_eff, N_in_eff = effective_shape

    N_in = min(N_out_eff, N_in_eff)
    N_out = max(N_out_eff, N_in_eff)
    base_M = max(1, _resolve_layerwise_value(args, "M", "M_schedule", layer_idx, 3, int))

    total_target = int(round((1 - sparsity) * N_in * N_out))
    degree_dist = getattr(args, "degree_dist", "fixed")  

    if degree_dist == "fixed":
        D_float = N_in * (1 - sparsity)
        if D_float % 1 == 0:
             connection_counts = [int(D_float)]*N_out
        else:
            K1 = int(D_float)
            K2 = K1 + 1
            # Handle potential division by zero if K1 == K2 (e.g., D_float is integer)
            if abs(K1 - K2) == 0:
                 count_K1 = N_out
            else:
                 count_K1 = int(round(abs(total_target - K2 * N_out) / abs(K1 - K2)))
            count_K2 = N_out - count_K1
            connection_counts = [K1] * count_K1 + [K2] * count_K2
    elif degree_dist == "gaussian":
        D_float = N_in * (1 - sparsity)
        connection_std = _resolve_effective_std(args, "degree_std", D_float, 1.0)
        samples = np.random.normal(D_float, connection_std, N_out)
        samples = np.clip(samples, 1, N_in)  
        connection_counts = _adjust_samples(samples, total_target)
    elif degree_dist == "uniform":
        D_float = N_in * (1 - sparsity)
        spread = getattr(args, "degree_spread", 4.0) * D_float
        samples = np.random.uniform(D_float-spread, D_float+spread, N_out)
        connection_counts = _adjust_samples(samples, total_target)
    elif degree_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
        center = (N_out - 1) / 2.0
        D_float = N_in * (1 - sparsity)
        sigma = _resolve_effective_std(args, "degree_std", D_float, 1.0)
        sigma = max(sigma, 1e-8)
        distances = np.abs(np.arange(N_out) - center)
        
        if degree_dist == "spatial_gaussian":
            weights = np.exp(-0.5 * (distances / sigma)**2)
        else:
            max_weight = np.exp(-0.5 * (0 / sigma)**2)
            weights = max_weight - np.exp(-0.5 * (distances / sigma)**2)
            weights = np.clip(weights, 0, None)
            
        samples = weights * (total_target / np.sum(weights)) if np.sum(weights) > 0 else np.ones(N_out)*(total_target/N_out)
        connection_counts = _adjust_samples(samples, total_target)
    else:
        raise ValueError(f"Unknown degree distribution: {degree_dist}")

    if degree_dist not in ["spatial_gaussian", "spatial_inversegaussian"]:
        random.shuffle(connection_counts)
    connection_counts = np.array(connection_counts)

    # Convert to numpy array for vector operations
    connection_counts = np.array(connection_counts, dtype=int)
    
    # 1. Initial clipping to valid range
    connection_counts = np.clip(connection_counts, 1, N_in)
    
    # 2. Gradual adjustment to reach exact total
    current_total = np.sum(connection_counts)
    diff = total_target - current_total
    
    # Create adjustment sequence based on difference
    if diff != 0:
        # Calculate how many nodes we can adjust
        adjustable_inc = (connection_counts < N_in).sum()
        adjustable_dec = (connection_counts > 1).sum()
        
        # Calculate maximum possible adjustment
        max_inc = adjustable_inc * (N_in - 1)
        max_dec = adjustable_dec * (N_in - 1)
        
        if diff > 0 and diff > max_inc:
            print(f"Warning: Cannot add {diff} connections (max possible: {max_inc}). Clipping.")
            diff = max_inc
        if diff < 0 and -diff > max_dec:
            print(f"Warning: Cannot remove {-diff} connections (max possible: {max_dec}). Clipping.")
            diff = -max_dec
        
        # Create probability distribution for adjustments
        probabilities = np.ones(N_out) / N_out  # Uniform distribution
        
        while diff != 0:
            if diff > 0:
                # Find all nodes that can be increased
                candidates = np.where(connection_counts < N_in)[0]
                if len(candidates) == 0:
                    break
                # Select random candidate weighted by probability
                if probabilities[candidates].sum() > 0:
                    idx = np.random.choice(candidates, p=probabilities[candidates]/probabilities[candidates].sum())
                    connection_counts[idx] += 1
                    diff -= 1
                else:
                    break
            else:
                # Find all nodes that can be decreased
                candidates = np.where(connection_counts > 1)[0]
                if len(candidates) == 0:
                    break
                # Select random candidate weighted by probability
                if probabilities[candidates].sum() > 0:
                    idx = np.random.choice(candidates, p=probabilities[candidates]/probabilities[candidates].sum())
                    connection_counts[idx] -= 1
                    diff += 1
                else:
                    break

    
    # Final validation
    final_total = np.sum(connection_counts)
    if final_total != total_target:
         print(f"Warning: Connection count mismatch: {final_total} vs {total_target} (Δ={final_total-total_target}). Final adjustment may be approximate.")

    if sum(connection_counts) != total_target:
        # Force correct total by adjusting first elements
        diff = total_target - sum(connection_counts)
        for i in range(abs(diff)):
            idx = i % N_out
            if diff > 0:
                connection_counts[idx] += 1
            else:
                connection_counts[idx] = max(1, connection_counts[idx] - 1)
    connection_counts = [max(1, min(c, N_in)) for c in connection_counts]
    # Initialize adjacency matrix
    adj = np.zeros((N_in, N_out), dtype=int)

    gamma = _resolve_layerwise_value(args, "gamma", "gamma_schedule", layer_idx, 0.5, float)
    gamma_dist = args.gamma_dist if args.gamma_dist is not None else "fixed"

    M_dist = getattr(args, "M_dist")
    M_vals = None
    gammas = []

    if M_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
        center_out = (N_out - 1) / 2.0
        sigma = _resolve_effective_std(args, "M_std", N_out, 0.10)
        sigma = max(sigma, 1e-8)
        distances = np.abs(np.arange(N_out) - center_out)
        
        if M_dist == "spatial_gaussian":
            weights = np.exp(-0.5 * (distances / sigma)**2)
        else:
            max_weight = 1.0
            min_weight = 0.1
            weights = max_weight - (max_weight - min_weight) * np.exp(-0.5 * (distances / sigma)**2)
            weights = np.clip(weights, min_weight, max_weight)
        
        sum_weights = np.sum(weights)
        if sum_weights == 0:
            weights = np.ones(N_out)  
        scaling_factor = (N_out * base_M) / sum_weights
        weights *= scaling_factor
        
        M_vals_float = weights.copy()
        M_vals = np.floor(M_vals_float).astype(int) 
        fractional = M_vals_float - M_vals
        
        remaining = (N_out * base_M) - np.sum(M_vals)
        if remaining > 0 and np.sum(fractional) > 0:
            probs = fractional / np.sum(fractional)
            extra_indices = np.random.choice(N_out, size=remaining, p=probs, replace=True)
            np.add.at(M_vals, extra_indices, 1)
        
        M_vals = np.clip(M_vals, 1, None)

    for j in range(N_out):
        if gamma_dist == "fixed":
            gamma_j = gamma
        elif gamma_dist == "gaussian":
            mean_gamma = gamma
            gamma_std = args.gamma_std*gamma
            gamma_j = np.clip(np.random.normal(mean_gamma, gamma_std), 0, 1)
            gammas.append(gamma_j)
        elif gamma_dist=="uniform":
            spread = 0.25
            gamma_j = np.random.uniform(gamma - spread, gamma + spread)
        elif gamma_dist == "spatial_gaussian":
            center_out = (N_out - 1) / 2.0
            distance = abs(j - center_out)
            max_distance = center_out
            if max_distance > 0:
                normalized_dist = distance / max_distance
                mean_gamma_j = 1.0 - normalized_dist  
            else:
                 mean_gamma_j = 1.0
            gamma_std = args.gamma_std*gamma
            gamma_j = np.random.normal(mean_gamma_j, gamma_std)
            gamma_j = np.clip(gamma_j, 0.0, 1.0)
        elif gamma_dist == "spatial_inversegaussian":
            center_out = (N_out - 1) / 2.0
            distance = abs(j - center_out)
            max_distance = center_out
            if max_distance > 0:
                mean_gamma_j = gamma * (distance / max_distance)
            else:
                 mean_gamma_j = 0.0
            gamma_std = getattr(args, "gamma_std", 0.1)
            gamma_j = np.random.normal(mean_gamma_j, gamma_std)
            gamma_j = np.clip(gamma_j, 0.0, 1.0)
        else:
            raise ValueError("Unknown gamma distribution: {}".format(gamma_dist))
        
        D_total = connection_counts[j]
        if M_dist == "fixed":
            M_j = base_M
        elif M_dist == "gaussian":
            M_std = getattr(args, "M_std", 0.10)
            M_j = np.random.normal(base_M, M_std / 2)
            M_j = int(np.round(np.clip(M_j, 1, D_total)))
        elif M_dist == "uniform":
            spread = getattr(args, "M_spread", base_M)
            M_j = np.random.uniform(base_M - spread, base_M + spread)
            M_j = int(np.round(np.clip(M_j, 1, D_total)))
        elif M_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
            M_j = M_vals[j]
            M_j = max(1, min(M_j, D_total)) 
        else:
            raise ValueError(f"Unknown M distribution: {M_dist}")
        base_window = D_total
        window_size = int(round(base_window + gamma_j * (N_in - base_window)))
        window_size = max(D_total, min(window_size, N_in))

        connections = pick_connections_for_output_node(
            j, N_in, N_out, sparsity, D_total, M_j, gamma_j, args
        )
        for i in connections:
            adj[i, j] = 1
    degrees = adj.sum(axis=0)
    # print("Degree stats:", np.min(degrees), np.max(degrees), np.mean(degrees))
    # --- REWIRING ---
    if args.random_rewiring != 0:
        total_edges = int(np.sum(adj))
        randomness = np.random.binomial(1, p=args.random_rewiring, size=total_edges)
        count = 0
        for i in range(N_in):
            for j in range(N_out):
                if adj[i, j] == 1:
                    if randomness[count] == 1:
                        adj[i, j] = 0 
                    count += 1

        removed_edges = total_edges - int(np.sum(adj))
        nrAdd = 0
        while nrAdd < removed_edges:
            i_rand = np.random.randint(0, N_in)
            j_rand = np.random.randint(0, N_out)
            if adj[i_rand, j_rand] == 0:
                adj[i_rand, j_rand] = 1
                nrAdd += 1
        # print("After rewiring, total edges:", np.sum(adj), "removed:", removed_edges)

    if w.shape[0] != N_in:
        return torch.LongTensor(adj).to(w.device).t()
    return torch.LongTensor(adj).to(w.device)

# --------------------------------------------------------------------------- #
# --- END: MODIFICATION FOR BOUNDED/WRAPPED DISPATCH ---
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# --- START: FUNCTIONS FOR WRAP-AROUND DENDRITIC TOPOLOGY ---
# --------------------------------------------------------------------------- #

def _adjust_samples_wrap(samples, target_total):
    """
    (Copied from Streamlit _adjust_samples_original)
    """
    samples, rounded = np.array(samples), np.round(samples).astype(int)
    
    # --- CORRECTED CODE ---
    clipped = np.clip(rounded, 1, None)
    current_total = np.sum(clipped)
    # --- END CORRECTION ---

    diff = target_total - current_total
    if diff != 0:
        fractional = samples - rounded
        if diff > 0:
            indices = np.argsort(-fractional)[:diff]
            clipped[indices] += 1
        else:
            reducible_mask = clipped > 1
            reducible_indices = np.where(reducible_mask)[0]
            if len(reducible_indices) > 0:
                sorted_indices = reducible_indices[np.argsort(fractional[reducible_indices])]
                for i in range(min(-diff, len(sorted_indices))): clipped[sorted_indices[i]] -= 1
    final_diff = target_total - np.sum(clipped)
    if final_diff > 0:
        for i in range(final_diff): clipped[i % len(clipped)] += 1
    elif final_diff < 0:
        removed = 0
        for i in range(len(clipped)):
            if clipped[i] > 1 and removed < -final_diff:
                clipped[i] -= 1
                removed += 1
    return clipped.tolist()

def symmetric_positions_wrap(center, D_total, window_size, N_in):
    """
    (Copied from Streamlit symmetric_positions_original)
    """
    half_window = (window_size - 1) // 2
    positions = np.linspace(center - half_window, center + half_window, D_total, dtype=int)
    positions = [(x % N_in) for x in positions]
    unique_positions = list(set(positions))
    while len(unique_positions) < D_total: 
        # Original code had a bug here, extending with itself. 
        # Replicating it, but a better fill would be random.
        # unique_positions.extend(unique_positions) 
        # Let's use a slightly more robust fill
        available = list(set(range(N_in)) - set(unique_positions))
        if not available: # all nodes are taken, just repeat
             available = list(range(N_in))
        needed = D_total - len(unique_positions)
        unique_positions.extend(random.sample(available, min(needed, len(available))))
        if len(unique_positions) < D_total: # still not enough?
             unique_positions.extend(random.choices(available, k=D_total - len(unique_positions)))


    return unique_positions[:D_total]


def _get_neuron_params_for_wrap(j, N_out, args, layer_idx=None):
    """
    (Copied from Streamlit _get_neuron_params)
    Helper to get gamma and M for a specific output neuron j.
    """
    # Get all parameters from args with defaults, without using SimpleNamespace
    gamma = _resolve_layerwise_value(args, "gamma", "gamma_schedule", layer_idx, 0.5, float)
    gamma_dist = getattr(args, "gamma_dist", "fixed")
    gamma_std = getattr(args, "gamma_std", 0.1)
    M = max(1, _resolve_layerwise_value(args, "M", "M_schedule", layer_idx, 3, int))
    M_dist = getattr(args, "M_dist", "fixed")
    M_std = getattr(args, "M_std", 0.10)
    # M_spread is handled differently below, directly from args
    sparsity = getattr(args, "sparsity", 0.9)
    # Let's assume the caller `create_dendritic_sparse_scheduler_wrap` will add N_in to args.
    N_in = getattr(args, "N_in", 1000) # Fallback N_in


    if gamma_dist == "fixed": gamma_j = gamma
    elif gamma_dist == "gaussian": gamma_j = np.random.normal(gamma, gamma_std)
    elif gamma_dist == "uniform":
        spread = 0.25
        gamma_j = np.random.uniform(gamma - spread, gamma + spread)
    elif gamma_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
        center_out, max_dist = (N_out - 1) / 2.0, (N_out - 1) / 2.0
        distance = abs(j - center_out)
        normalized_dist = distance / max_dist if max_dist > 0 else 0
        mean_gamma_j = (1.0 - normalized_dist) if gamma_dist == "spatial_gaussian" else (gamma * normalized_dist)
        gamma_j = np.random.normal(mean_gamma_j, gamma_std)
    
    gamma_j = np.clip(gamma_j, 0.0, 1.0)
    
    # D_total_avg is the average *input degree* for an *output neuron*
    D_total_avg = N_in * (1 - sparsity)

    if M_dist == "fixed": M_j = M
    elif M_dist == "gaussian": M_j = np.random.normal(M, M_std)
    elif M_dist == "uniform":
        spread = getattr(args, "M_spread", M) # Use M as default for M_spread
        M_j = np.random.uniform(M - spread, M + spread)
    elif M_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
        center_out = (N_out - 1) / 2.0
        sigma = _resolve_effective_std(args, "M_std", N_out, 0.10)
        sigma = max(sigma, 1e-8)
        distance = abs(j - center_out)
        if M_dist == "spatial_gaussian": weight = np.exp(-0.5 * (distance / sigma)**2)
        else: weight = 1.0 - 0.9 * np.exp(-0.5 * (distance / sigma)**2)
        M_j = weight * M * 2 # Why * 2? Replicating Streamlit code.
    
    M_j = int(np.round(np.clip(M_j, 1, D_total_avg)))
    return gamma_j, M_j


def pick_connections_for_output_node_wrap(j, N_in, N_out, D_total, M, gamma, args):
    """
    (Copied from Streamlit pick_connections_for_output_node_original)
    Selects connections for an output node using modulo-based WRAP-AROUND logic.
    """
    base_center = j * (N_in / N_out)
    center = int(round(base_center)) % N_in
    window_size = int(round(D_total + gamma * (N_in - D_total)))
    window_size = max(D_total, min(window_size, N_in))
    window_start = center - window_size // 2
    uniform_centers = np.linspace(window_start, window_start + window_size, M, endpoint=False) + window_size/(2*M)
    group_centers = (1 - gamma) * center + gamma * uniform_centers
    group_centers = [int(round(gc)) % N_in for gc in group_centers]
    
    connections = []
    
    if args.synaptic_dist == "fixed":
        if gamma == 0: 
            return symmetric_positions_wrap(center, D_total, window_size, N_in)
        base, remainder = D_total // M, D_total % M
        group_sizes = [base + 1] * remainder + [base] * (M - remainder)
        random.shuffle(group_sizes)
        for gc, g_size in zip(group_centers, group_sizes):
            half = g_size // 2
            connections.extend([(gc - half + k) % N_in for k in range(g_size)])
            
    elif args.synaptic_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
        distances = [min(abs(gc - base_center), N_in - abs(gc - base_center)) for gc in group_centers]
        sigma = _resolve_effective_std(args, "synaptic_std", N_in, 0.30)
        sigma = max(sigma, 1e-8)
        if args.synaptic_dist == "spatial_gaussian": 
            gaussian_vals = np.exp(-0.5 * (np.array(distances)/sigma)**2)
        else:
            max_dist = np.max(distances) if distances else 0
            inverse_distances = max_dist - np.array(distances)
            gaussian_vals = np.exp(-0.5 * (inverse_distances/sigma)**2)
        
        probs = gaussian_vals / np.sum(gaussian_vals) if np.sum(gaussian_vals) > 0 else np.ones(M)/M
        group_assignments = np.random.choice(M, size=D_total, p=probs)
        group_sizes = np.bincount(group_assignments, minlength=M)
        
        for gc, size in zip(group_centers, group_sizes):
            connections.extend(get_closest_nodes_centered(gc, N_in, size))
            
    else: # Default to "fixed" for "uniform" or other undefined dists in this model
        # print(f"Warning: Synaptic distribution '{args.synaptic_dist}' will use 'fixed' logic for wrap-around model.")
        base, remainder = D_total // M, D_total % M
        group_sizes = [base + 1] * remainder + [base] * (M - remainder)
        random.shuffle(group_sizes)
        for gc, g_size in zip(group_centers, group_sizes):
            half = g_size // 2
            connections.extend([(gc - half + k) % N_in for k in range(g_size)])

    unique_connections = list(set(connections))
    
    if len(unique_connections) < D_total:
        needed = D_total - len(unique_connections)
        available = list(set(range(N_in)) - set(unique_connections))
        if not available: # All nodes are connected, just pick random ones
            available = list(range(N_in))
        
        if len(available) < needed:
            # Need more than available, sample with replacement
            unique_connections.extend(random.choices(available, k=needed))
        else:
            # Sample without replacement
            unique_connections.extend(random.sample(available, needed))
            
    return unique_connections[:D_total]


def create_dendritic_sparse_scheduler_wrap(sparsity, w, args, layer_idx=None):
    """
    (Copied from Streamlit create_dendritic_sparse_scheduler_original)
    Creates the WRAP-AROUND (modulo) dendritic topology.
    """
    
    if args.mirrored:
        is_mirrored = (layer_idx is not None and layer_idx % 2 != 0)

    effective_shape = (w.shape[1], w.shape[0]) if args.mirrored else w.shape

    if not getattr(args, "suppress_topology_logging", False):
        if args.mirrored:
            print(f"  - Layer {layer_idx}: Applying MIRRORED dendritic topology (Wrap).")
        elif layer_idx is not None:
            print(f"  - Layer {layer_idx}: Applying standard dendritic topology (Wrap).")

    N_out_eff, N_in_eff = effective_shape

    N_in = min(N_out_eff, N_in_eff)
    N_out = max(N_out_eff, N_in_eff)
    base_M = max(1, _resolve_layerwise_value(args, "M", "M_schedule", layer_idx, 3, int))

    # Add N_in to args for _get_neuron_params_for_wrap to use
    if not hasattr(args, "N_in"):
        # This is a bit of a workaround, modifying args
        try:
            args.N_in = N_in
        except AttributeError:
            # Handle cases where args is not a SimpleNamespace (e.g. read-only)
            # In this case, we rely on the default fallback in _get_neuron_params_for_wrap
            pass 
        
    total_target = int(round((1 - sparsity) * N_in * N_out))
    degree_dist = getattr(args, "degree_dist", "fixed")
    
    if degree_dist == "fixed":
        D_float = N_in * (1 - sparsity)
        K1, K2 = int(D_float), int(D_float) + 1
        count_K2 = int(round((total_target - K1 * N_out) / (K2 - K1))) if (K2 - K1) != 0 else 0
        count_K1 = N_out - count_K2
        connection_counts = [K1] * count_K1 + [K2] * count_K2
        
    elif degree_dist in ["gaussian", "uniform"]:
        D_float = N_in * (1 - sparsity)
        if degree_dist == "gaussian":
            std = _resolve_effective_std(args, "degree_std", D_float, 1.0)
            samples = np.random.normal(D_float, std, N_out)
        else:
            spread = getattr(args, "degree_spread", 4 * D_float)
            samples = np.random.uniform(D_float - spread, D_float + spread, N_out)
        samples = np.clip(samples, 1, N_in)
        connection_counts = _adjust_samples_wrap(samples, total_target)
        
    elif degree_dist in ["spatial_gaussian", "spatial_inversegaussian"]:
        center = (N_out - 1) / 2.0
        D_float = N_in * (1 - sparsity) # Avg degree
        sigma = _resolve_effective_std(args, "degree_std", D_float, 1.0)
        sigma = max(sigma, 1e-8)
        distances = np.abs(np.arange(N_out) - center)
        if degree_dist == "spatial_gaussian": 
            weights = np.exp(-0.5 * (distances / sigma)**2)
        else: 
            weights = 1 - np.exp(-0.5 * (distances / sigma)**2)
        samples = weights * (total_target / np.sum(weights)) if np.sum(weights) > 0 else np.ones(N_out)*(total_target/N_out)
        connection_counts = _adjust_samples_wrap(samples, total_target)
    else: 
        raise ValueError(f"Unknown degree distribution: {degree_dist}")
        
    if degree_dist not in ["spatial_gaussian", "spatial_inversegaussian"]: 
        random.shuffle(connection_counts)
        
    adj = np.zeros((N_in, N_out), dtype=int)
    
    for j in range(N_out):
        gamma_j, M_j = _get_neuron_params_for_wrap(j, N_out, args, layer_idx=layer_idx)
        D_total = connection_counts[j]
        M_j = max(1, min(M_j, D_total))
        connections = pick_connections_for_output_node_wrap(j, N_in, N_out, D_total, M_j, gamma_j, args)
        for i in connections: 
            adj[i, j] = 1

    # --- REWIRING (Copied from main file's create_dendritic_sparse_scheduler) ---
    if args.random_rewiring != 0:
        total_edges = int(np.sum(adj))
        randomness = np.random.binomial(1, p=args.random_rewiring, size=total_edges)
        count = 0
        for i in range(N_in):
            for j in range(N_out):
                if adj[i, j] == 1:
                    if randomness[count] == 1:
                        adj[i, j] = 0 
                    count += 1

        removed_edges = total_edges - int(np.sum(adj))
        nrAdd = 0
        while nrAdd < removed_edges:
            i_rand = np.random.randint(0, N_in)
            j_rand = np.random.randint(0, N_out)
            if adj[i_rand, j_rand] == 0:
                adj[i_rand, j_rand] = 1
                nrAdd += 1
        # print("After rewiring, total edges:", np.sum(adj), "removed:", removed_edges)

    if w.shape[0] != N_in:
        return torch.LongTensor(adj).to(w.device).t()
    return torch.LongTensor(adj).to(w.device)



def create_ws_sparse_scheduler(sparsity, w, args):
    indim = min(w.shape[0], w.shape[1])
    outdim = max(w.shape[0], w.shape[1])

    K = (1- sparsity) * indim
    
    K1 = int(K)
    K2 = int(K) + 1
    my_list = [K1] * int(outdim * (K2 - K)) + [K2] * int(outdim * (K-K1) + 1)
    random.shuffle(my_list)
    
    adj = np.zeros((indim, outdim))

    rate = indim/outdim
    random.shuffle(my_list)
    for i in range(outdim):
        idx = [(int(i*rate-my_list[i]/2) + j) % indim for j in range(my_list[i])]
        adj[idx, i] = 1
        
    # rewiring
    if args.random_rewiring != 0:
        randomness = np.random.binomial(1, p=args.random_rewiring, size=int(np.sum(adj)))
        # print(randomness)
        count = 0
        for i in range(indim):
            for j in range(outdim):
                if adj[i][j] == 1:
                    if randomness[count] == 1:
                        adj[i][j] = 0
                    
                    count += 1
        
        # regrow
        noRewires = int((1-sparsity) * indim * outdim) - np.sum(adj)
        nrAdd = 0
        while (nrAdd < noRewires):
            i = np.random.randint(0, indim)
            j = np.random.randint(0, outdim)
            if adj[i][j] == 0:
                nrAdd += 1
                adj[i][j] = 1
        
        print(np.sum(adj), noRewires)
    if w.shape[0] != indim:
        return torch.LongTensor(adj).to(w.device).t()

    return torch.LongTensor(adj).to(w.device)
    # layer.weight_mask = torch.LongTensor(adj).to(layer.device)

def get_radix_factors(N):
    """
    Decomposes N into a list of prime factors/radices. 
    Defaults to base-2 decomposition if N is a power of 2, 
    otherwise finds nearest prime factors.
    """
    factors = []
    d = 2
    temp = N
    while d * d <= temp:
        while temp % d == 0:
            factors.append(d)
            temp //= d
        d += 1
    if temp > 1:
        factors.append(temp)
    return factors

def create_radix_sparse_scheduler(sparsity, w, args):
    """
    Implements the Mixed-Radix Topology generation from Robinett & Kepner (2019).
    Ref: "Neural Network Topologies for Sparse Training"
    
    Implements Equation (1): W_i = sum(P^(j * v_i)) 
    and the Algorithm in Figure 4.
    """
    device = w.device
    rows, cols = w.shape
    
    # RadiX-Net topology is naturally square based on the product of radices N'.
    # We determine a size N' >= max(rows, cols).
    target_dim = max(rows, cols)
    
    # Determine Radices (N_1, ..., N_L)
    # If args.radix_factors is provided (list of ints), use it.
    # Otherwise, auto-calculate factors for the target dimension.
    if hasattr(args, 'radix_factors') and args.radix_factors is not None:
        radices = args.radix_factors
        N_prime = int(np.prod(radices))
        # Ensure the defined system is large enough, if not, pad the last radix
        if N_prime < target_dim:
             multiplier = int(np.ceil(target_dim / N_prime))
             radices.append(multiplier)
             N_prime *= multiplier
    else:
        # Default behavior: Pad to nearest reasonably factorable number or just factorize target_dim
        # For strict X-Net (subset of RadiX-Net), these would be all 2s.
        # Here we simply factorize the dimension to create the mixed-radix system.
        radices = get_radix_factors(target_dim)
        N_prime = int(np.prod(radices))

    # Initialize W as zero matrix of size N' x N' [cite: 141]
    # We use indices representation for efficiency as N' can be large
    indices_src = []
    indices_dst = []
    
    # P is a cyclic permutation matrix. P^k corresponds to rolling indices by k.
    # We construct W by accumulating these identity shifts.
    
    # Place Value (pv) accumulator, see Algorithm Fig 4 [cite: 139]
    pv = 1
    
    # We collect all valid shifts (j * pv)
    all_shifts = []
    
    # Loop through radices (N in N*) [cite: 140]
    for r in radices:
        # For j = 0 to N-1 [cite: 142]
        for j in range(r):
            shift = j * pv
            all_shifts.append(shift)
            
        pv *= r # [cite: 146]

    # Construct the topology using the collected shifts
    # Eq (1): W = sum(P^(shift)) 
    # This means node 'u' connects to 'v' if v = (u + shift) mod N_prime
    
    # We only need to compute this for the 'rows' we actually intend to keep
    # to save memory, but RadiX structure implies specific connectivity.
    # We create the full N_prime adjacency logic but only store relevant edges.
    
    # Vectorized creation:
    base_indices = torch.arange(N_prime, device=device)
    
    # Create mask
    mask = torch.zeros((N_prime, N_prime), device=device, dtype=torch.float32)
    
    for shift in all_shifts:
        # P^k is equivalent to rolling the identity matrix or mapping i -> (i+shift)%N
        dest_indices = (base_indices + shift) % N_prime
        mask[base_indices, dest_indices] = 1.0

    # 4. Slice back to original dimensions (N_in x N_out)
    # Robinett et al. discuss using Kronecker products for resizing[cite: 170], 
    # but for initialization of an arbitrary layer size, slicing the 
    # fundamental mixed-radix topology preserves the expander properties locally.
    
    # Handle Transpose: The paper defines edges U_i-1 -> U_i. 
    # PyTorch weights are (out_features, in_features). 
    # We generate (in, out) then transpose if necessary.
    
    final_mask = mask[:rows, :cols]
    
    # 5. Sparsity Check/Adjustment (Optional)
    # RadiX-Net density is deterministic based on radices Eq (4)[cite: 180].
    # If the generated mask is denser than target sparsity, we may need to prune 
    # to maintain fair comparison, though strict RadiX-Net does not prune.
    # Below acts as a safeguard to match the requested 'sparsity' arg if desired,
    # otherwise it returns the strict RadiX topology.
    
    current_density = final_mask.sum() / final_mask.numel()
    target_density = 1 - sparsity
    
    if hasattr(args, 'strict_radix') and args.strict_radix:
        pass # Keep deterministic topology
    elif current_density > target_density:
        # If we are too dense, randomly prune extra edges to match baseline fairness
        num_keep = int(final_mask.numel() * target_density)
        ones_indices = torch.nonzero(final_mask)
        perm = torch.randperm(ones_indices.size(0))
        keep_indices = ones_indices[perm[:num_keep]]
        new_mask = torch.zeros_like(final_mask)
        new_mask[keep_indices[:, 0], keep_indices[:, 1]] = 1.0
        final_mask = new_mask

    return final_mask

def create_cws_sparse_scheduler(sparsity, w, args):
    indim, outdim = min(w.shape), max(w.shape)
    device = w.device

    # 1. ring-lattice ---------------------------------------------------
    k          = (1 - sparsity) * indim
    k_low      = int(np.floor(k))
    k_high     = k_low + 1
    n_high     = int(round(outdim * (k - k_low)))
    degrees    = np.array([k_high]*n_high + [k_low]*(outdim-n_high))
    np.random.shuffle(degrees)

    adj = np.zeros((indim, outdim), np.uint8)
    ratio = indim/outdim
    for col, d in enumerate(degrees):
        start = int(round(col*ratio - d/2))
        adj[(start + np.arange(d)) % indim, col] = 1

    # 2. drop edges -----------------------------------------------------
    p = getattr(args, "random_rewiring", 0.0)
    if p > 0:
        e      = np.argwhere(adj)            # (N,2)
        keep   = np.random.rand(len(e)) > p
        adj[:] = 0
        adj[e[keep,0], e[keep,1]] = 1

    # 3. global Gaussian regrowth --------------------------------------
    target  = int((1-sparsity)*indim*outdim)
    missing = target - int(adj.sum())
    if missing:
        sx, sy = args.sigma_x, args.sigma_y   # already in **cells**
        rho    = args.rho
        cov    = np.array([[sx**2, rho*sx*sy],
                           [rho*sx*sy, sy**2]])
        mean   = np.array([indim/2, outdim/2])

        batch  = 2048
        stuck  = 0
        while missing:
            pts  = np.random.multivariate_normal(mean, cov, batch)
            ii   = np.mod(np.rint(pts[:,0]).astype(int), indim)
            jj   = np.mod(np.rint(pts[:,1]).astype(int), outdim)

            flat = np.unique(ii*outdim + jj)          # drop duplicates
            free = flat[adj.ravel()[flat] == 0]       # keep only zeros
            take = free[:missing]
            adj.ravel()[take] = 1
            gained   = take.size
            missing -= gained

            # adapt batch / σ if progress is poor
            if gained < 0.01*batch:
                stuck += 1
            else:
                stuck  = 0
            if stuck >= 5:
                sx *= 1.5; sy *= 1.5
                cov[0,0], cov[1,1] = sx**2, sy**2
                cov[0,1] = cov[1,0] = rho*sx*sy
                stuck, batch = 0, min(batch*2, 65536)

            # fallback to uniform for the very last few %
            if missing and missing < 0.05*target*p:
                zeros = np.where(adj.ravel() == 0)[0]
                picks = np.random.choice(zeros, missing, replace=False)
                adj.ravel()[picks] = 1
                missing = 0

    mask = torch.from_numpy(adj).long().to(device)
    return mask.t() if w.shape[0] != indim else mask

def create_ws1_sparse_scheduler(sparsity, w, args):
    device = w.device
    indim = min(w.shape[0], w.shape[1])
    outdim = max(w.shape[0], w.shape[1])

    K = (1- sparsity) * indim
    
    K1 = int(K)
    K2 = int(K) + 1
    my_list = [K1] * int(outdim * (K2 - K)) + [K2] * int(outdim * (K-K1) + 1)
    random.shuffle(my_list)
    
    adj = np.zeros((indim, outdim))

    rate = indim/outdim
    random.shuffle(my_list)
    for i in range(outdim):
        idx = [(int(i*rate-my_list[i]/2) + j) % indim for j in range(my_list[i])]
        adj[idx, i] = 1
        
    # rewiring
    if args.random_rewiring > 0:
        target_links = int(adj.sum())
        alpha = None
        if args.delta < 1.0:
            alpha = args.delta / (1.0 - args.delta)          # exponent ≥ 0

        for j in range(outdim):                              # one *column*
            col_links = np.flatnonzero(adj[:, j])            # current 1-positions
            n_rewire  = int(len(col_links) * args.random_rewiring)
            if n_rewire == 0:
                continue

            # 1) disconnect a random subset of existing links -------------------
            victims = np.random.choice(col_links, size=n_rewire, replace=False)
            adj[victims, j] = 0

            # 2) re-grow them using S_ij-weighted sampling ----------------------
            for _ in range(n_rewire):
                free = np.flatnonzero(adj[:, j] == 0)
                if free.size == 0:
                    break  # column saturated – shouldn’t happen

                if args.delta == 1.0:
                    # δ = 1  ⇒ deterministically pick row(s) closest to diagonal
                    d  = np.abs(free - (j % indim))
                    d  = np.minimum(d, indim - d)            # ring distance
                    new_i = free[d == d.min()][0]            # pick first min-d row
                else:
                    # δ ∈ (0,1)  ⇒ sample with probability  S_ij^{-α}
                    d  = np.abs(free - (j % indim))
                    d  = np.minimum(d, indim - d)
                    S  = 1.0 + d
                    w  = S ** (-alpha)                       # weight ↓ as distance ↑
                    p  = w / w.sum()
                    new_i = np.random.choice(free, p=p)

                adj[new_i, j] = 1                           # add new link

        # (optional debug)
        assert adj.sum() == target_links, \
               "Degree changed during rewiring – check logic"
        
    mask = torch.from_numpy(adj).long().to(device)
    return mask.t() if w.shape[0] != indim else mask


def create_ws2_sparse_scheduler(sparsity, w, args):
    device = w.device
    indim  = min(w.shape[0], w.shape[1])
    outdim = max(w.shape[0], w.shape[1])

    # ---------- 1. build the deterministic ring-band sparsity  ----------
    K        = (1 - sparsity) * indim
    K1, K2   = int(K), int(K) + 1
    my_list  = [K1] * int(outdim * (K2 - K)) + [K2] * int(outdim * (K - K1) + 1)
    random.shuffle(my_list)

    adj      = np.zeros((indim, outdim), dtype=np.int8)
    rate     = indim / outdim
    for i in range(outdim):
        idx = [(int(i * rate - my_list[i] / 2) + j) % indim for j in range(my_list[i])]
        adj[idx, i] = 1

    # ---------- 2. remember that initial band so we can block it later  ----------
    band_mask = adj.astype(bool)        # True == position was on the original band

    # ---------- 3. random rewiring, but only to off-band rows  ----------
    if args.random_rewiring > 0:
        target_links = int(adj.sum())    # for the final assert
        alpha = None
        if args.delta < 1.0:
            alpha = args.delta / (1.0 - args.delta)   # α ≥ 0

        for j in range(outdim):                       # work column-wise
            col_links = np.flatnonzero(adj[:, j])
            n_rewire  = int(len(col_links) * args.random_rewiring)
            if n_rewire == 0:
                continue

            # 1) cut a random subset of existing links
            victims = np.random.choice(col_links, size=n_rewire, replace=False)
            adj[victims, j] = 0

            # 2) add the same number of off-band links
            for _ in range(n_rewire):
                free = np.flatnonzero( (adj[:, j] == 0) & (~band_mask[:, j]) )
                if free.size == 0:          # all off-band rows already filled
                    break                  # -> skip, keeps sparsity but may drop a link

                if args.delta == 1.0:
                    d      = np.abs(free - (j % indim))
                    d      = np.minimum(d, indim - d)       # ring distance
                    new_i  = free[d == d.min()][0]          # first closest row
                else:
                    d      = np.abs(free - (j % indim))
                    d      = np.minimum(d, indim - d)
                    S      = 1.0 + d
                    w_prob = S ** (-alpha)
                    p      = w_prob / w_prob.sum()
                    new_i  = np.random.choice(free, p=p)

                adj[new_i, j] = 1

        # (optional sanity-check)
        assert adj.sum() == target_links, \
               "Degree changed during rewiring – check logic"

    mask = torch.from_numpy(adj).long().to(device)
    return mask.t() if w.shape[0] != indim else mask

def create_ws3_sparse_scheduler(sparsity, w, args):
    delta = args.delta
    if not (0.0 <= sparsity < 1.0):
        raise ValueError("'sparsity' must be in [0, 1).")
    if not (0.0 <= delta <= 1.0):
        raise ValueError("'delta' must be in [0, 1].")

    device = w.device
    in_dim  = min(w.shape[0], w.shape[1])
    out_dim = max(w.shape[0], w.shape[1])

    K_float = (1.0 - sparsity) * out_dim
    total_links = int(round(K_float * in_dim))

    # build row_degrees according to degree_dist
    if getattr(args, "degree_dist", None) == "uniform":
        # start each row with 1 link
        if total_links < in_dim:
            raise ValueError("Total links < number of rows: cannot give each row degree 1")
        # remaining links to distribute
        rem = total_links - in_dim
        # initialize degrees
        row_degrees = [1] * in_dim
        # uniformly pick rows to add the remaining links
        for _ in range(rem):
            i = random.randrange(in_dim)
            row_degrees[i] += 1
    else:
        # original “rounded” distribution
        K1, K2 = int(K_float), int(K_float) + 1
        # how many rows get K2 vs K1 so that sum = K_float * in_dim
        n_K2 = int(round(in_dim * (K_float - K1))) 
        n_K1 = in_dim - n_K2
        row_degrees = [K1]*n_K1 + [K2]*n_K2
        random.shuffle(row_degrees)

    # prepare distance-weight exponent
    alpha = None if delta == 0.0 else (1.0 - delta) / delta

    # build adjacency by sampling each row
    adj = np.zeros((in_dim, out_dim), dtype=np.int8)
    for i, Ki in enumerate(row_degrees):
        if Ki <= 0:
            continue

        center = (i* (out_dim // in_dim)) % out_dim 
        distances = np.abs(np.arange(out_dim) - center)
        distances = np.minimum(distances, out_dim - distances)  # ring distance

        if delta == 0.0:
            # pick the Ki closest columns
            chosen = np.argsort(distances)[:Ki]
        else:
            # probabilistic: sample without replacement with weight ∝ (1 + d)^(-α)
            S = 1.0 + distances
            weights = S ** (-alpha)
            weights = weights / weights.sum()
            chosen = np.random.choice(out_dim, size=Ki, replace=False, p=weights)

        adj[i, chosen] = 1

    mask = torch.from_numpy(adj).long().to(device)
    # transpose if w was “transposed” relative to out_dim
    return mask.t() if w.shape[1] != out_dim else mask

def is_prime(n):
    """
    Checks if a number is prime.
    Note: This function is not used by the new rigorous algorithm
    but is kept as a utility.
    """
    if n <= 1: return False
    if n <= 3: return True
    if n % 2 == 0 or n % 3 == 0: return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0: return False
        i += 6
    return True

def calculate_barrier(adj_matrix, x):
    """
    Calculates the barrier function for a given adjacency matrix.
    This is based on the trace of the matrix exponential.
    """
    # The matrix exponential is computationally expensive
    exp_matrix = expm(x * adj_matrix.toarray())
    return np.trace(exp_matrix)

def verify_ramanujan_property(adj_matrix, d):
    """
    Verifies if a d-regular bipartite graph meets the Ramanujan property
    by checking its second-largest eigenvalue against the theoretical bound.
    """
    print("\n--- Ramanujan Property Verification ---")
    if d < 2:
        print("Verification skipped: Degree (d) must be >= 2.")
        return
    n = adj_matrix.shape[0]
    
    # Construct the full (2n x 2n) adjacency matrix for the bipartite graph
    full_adj = csc_matrix((2*n, 2*n), dtype=np.float64)
    full_adj[:n, n:] = adj_matrix
    full_adj[n:, :n] = adj_matrix.T
    
    # Calculate all eigenvalues of the symmetric matrix
    eigenvalues = eigvalsh(full_adj.toarray())
    
    # The second-largest eigenvalue for a bipartite graph
    lambda_2 = eigenvalues[-2]
    
    # The theoretical Ramanujan bound for a d-regular graph
    ramanujan_bound = 2 * math.sqrt(d - 1)
    is_ramanujan = abs(lambda_2) <= ramanujan_bound
    
    print(f"Graph Degree (d): {d}")
    print(f"Second-largest eigenvalue |λ₂|: {abs(lambda_2):.4f}")
    print(f"Ramanujan bound (2*sqrt(d-1)): {ramanujan_bound:.4f}")
    print(f"Is the generated graph Ramanujan? {'✅ Yes' if is_ramanujan else '❌ No'}")
    print("-------------------------------------")

def construct_ramanujan_graph(n, d):
    """
    Constructs a d-regular bipartite Ramanujan graph on n x n vertices
    using a rigorous, deterministic algorithm based on the method of
    interlacing polynomials and barrier functions.
    """
    print(f"Rigorously constructing a {d}-regular graph of size {n}x{n}...")

    # Step 1: Create 'd' random permutation matrices (perfect matchings)
    matchings = []
    for _ in range(d):
        permutation = np.random.permutation(n)
        p_matrix = csc_matrix((np.ones(n), (np.arange(n), permutation)), shape=(n, n))
        matchings.append(p_matrix)

    # Step 2: Set up the barrier function parameter 'x'
    # This value is derived from the proof and is crucial for enforcing the bound.
    x = np.arccosh(d / (2 * math.sqrt(d - 1))) / (2 * math.sqrt(d - 1))
    
    # A_full is the (2n x 2n) adjacency matrix being built iteratively
    A_full = csc_matrix((2*n, 2*n), dtype=np.float64)

    # Step 3: Iteratively and deterministically choose signs for each matching
    for i in range(d):
        M_i = matchings[i]
        
        # Create the full (2n x 2n) version of the current matching
        M_full = csc_matrix((2*n, 2*n), dtype=np.float64)
        M_full[:n, n:] = M_i
        M_full[n:, :n] = M_i.T
        
        # Define the two potential next states for the graph
        A_plus = A_full + M_full
        A_minus = A_full - M_full
        
        # Calculate the barrier score for both choices
        barrier_plus = calculate_barrier(A_plus, x) + calculate_barrier(A_plus, -x)
        barrier_minus = calculate_barrier(A_minus, x) + calculate_barrier(A_minus, -x)

        # Deterministically choose the sign that minimizes the barrier function
        if barrier_plus < barrier_minus:
            A_full = A_plus
            print(f"Step {i+1}/{d}: Chose sign '+' (Barrier: {barrier_plus:.4f})")
        else:
            A_full = A_minus
            print(f"Step {i+1}/{d}: Chose sign '-' (Barrier: {barrier_minus:.4f})")

    # The final bi-adjacency matrix is the top-right block
    final_bi_adj = np.abs(A_full[:n, n:].toarray())
    
    # Verify the final graph's properties before returning
    verify_ramanujan_property(csc_matrix(final_bi_adj), d)
    
    return final_bi_adj

def create_ramanujan_sparse_scheduler(sparsity, w, args):
    """
    Creates a sparse mask by generating a d-regular bipartite Ramanujan graph
    of the specified dimensions. This replaces the previous embedding method.
    """
    outdim, indim = w.shape
    
    # This algorithm is designed for square (n x n) layers.
    if outdim != indim:
        print(f"Warning: Advanced Ramanujan construction is for square matrices. "
              f"Using min({outdim}, {indim}) as the dimension 'n'.")
    n = min(outdim, indim)
    
    # The degree 'd' is determined by the target sparsity.
    # For a d-regular graph, sparsity = 1 - (d / n).
    d = int(round(n * (1.0 - sparsity)))
    if d < 3:
        d = 3
        print(f"Warning: Target sparsity {sparsity} implies degree d<3. Forcing d=3.")

    # Construct the n x n Ramanujan graph
    ramanujan_adj = construct_ramanujan_graph(n, d)
    
    # Place the generated graph into the final mask, padding if necessary
    full_mask_np = np.zeros((outdim, indim), dtype=np.float32)
    full_mask_np[:n, :n] = ramanujan_adj
    
    mask = torch.from_numpy(full_mask_np).to(torch.long).to(w.device)
    
    # Final statistics report
    actual_connections = mask.sum().item()
    total_possible = mask.numel()
    actual_sparsity = 1.0 - (actual_connections / total_possible)
    
    print(f"\n--- Final Sparsity Check ---")
    print(f"Target Sparsity:  {sparsity:.4f} (implies degree d={d})")
    print(f"Actual Sparsity:  {actual_sparsity:.4f}")
    print(f"--------------------------")
    
    return mask


def create_ws_cross_scheduler(sparsity, w, args):
    """
    Watts-Strogatz 'cross' variant:
      – Same expected in-degree (K) as the original scheduler
      – Half of the neighbours lie on the main diagonal, the other half on the anti-diagonal
      – Rewiring and regrowth behave exactly as before
    """
    device = w.device
    indim  = min(w.shape[0], w.shape[1])
    outdim = max(w.shape[0], w.shape[1])

    # ---------- degree distribution ----------------------------------------------------------
    K_float = (1.0 - sparsity) * indim
    K1, K2  = int(K_float), int(K_float) + 1
    my_list = np.empty(outdim, dtype=np.int16)
    my_list[: int(outdim * (K2 - K_float))]         = K1
    my_list[int(outdim * (K2 - K_float)) :]         = K2
    np.random.shuffle(my_list)

    # ---------- make the two diagonals -------------------------------------------------------
    # offsets around each centre: [-k//2, …, 0, … k//2]
    max_k = my_list.max()          # small (≲ dozens), good for broadcasting
    offsets = np.arange(max_k) - max_k // 2         # shape (max_k,)

    # per-column centre of each diagonal
    cols = np.arange(outdim)
    rate = indim / outdim
    c_main  = (cols * rate).astype(np.int64)           # ↘︎
    c_cross = (indim - 1 - cols * rate).astype(np.int64)  # ↙︎

    # build row indices with broadcasting, then mod & clip
    idx_main  = (c_main[:, None]  + offsets[None, :]) % indim  # (outdim, max_k)
    idx_cross = (c_cross[:, None] + offsets[None, :]) % indim

    # create dense mask on the CPU first
    adj = np.zeros((indim, outdim), dtype=np.int8)

    # we cannot write whole (outdim, max_k) blocks because each column has its own k
    for col, k in enumerate(my_list):
        if k == 0:
            continue
        k_main  = (k + 1) // 2
        k_cross =  k       // 2
        adj[idx_main[col, :k_main],   col] = 1
        adj[idx_cross[col, :k_cross], col] = 1

    nnz = adj.sum()

    # ---------- rewiring ---------------------------------------------------------------------
    if args.random_rewiring:
        # 1. pick the edges to drop -------------------------------------------
        ones_r, ones_c = np.nonzero(adj)
        keep = np.random.rand(nnz) >= args.random_rewiring
        adj[ones_r[~keep], ones_c[~keep]] = 0
        nnz = keep.sum()

        # 2. regrow anywhere we still have zeros --------------------------------
        target = int((1.0 - sparsity) * indim * outdim)
        missing = target - nnz
        if missing > 0:
            zeros_r, zeros_c = np.nonzero(adj == 0)          # all zero cells
            pick = np.random.choice(len(zeros_r), missing, replace=False)
            adj[zeros_r[pick], zeros_c[pick]] = 1
            nnz = target                                     # now full

    # ---------- tensor to the right shape and device -------------------------
    adj_t = torch.from_numpy(adj).to(device, dtype=torch.long)
    return adj_t.t() if w.shape[0] != indim else adj_t



def spatial_sort_order(N):
    """
    Return a list of length N giving the “center→halves→quarters→…” positions:
    e.g. for N=8 → [4,2,5,1,3,6,0,7]
    """
    positions = []
    k = 1
    Nminus1 = N - 1
    while len(positions) < N:
        for m in range(k):
            pos = round((2*m + 1) / (2*k) * Nminus1)
            if pos not in positions:
                positions.append(pos)
                if len(positions) == N:
                    break
        k *= 2
    return positions

def create_BHI_sparse_scheduler(sparsity, w, args, is_last_layer=False):
    Ni, No = w.shape
    transposed = False
    # Ensure N_out >= N_in
    if No < Ni or (No % Ni) != 0:
        Ni, No = No, Ni
        transposed = True

    adj, *_ = nPSO_bipartite(
        Ni, No,
        sparsity,
        args.BHI_T,
        args.BHI_gamma,
        args.BHI_distr,
        args.rewire_mode
    )

    # get dense matrix
    if hasattr(adj, "toarray"):
        mat = adj.toarray().astype(int)
    else:
        mat = np.array(adj, dtype=int)

    def spatial_sort_order(N):
        order = []
        queue = [(0, N)]
        while queue and len(order) < N:
            start, end = queue.pop(0)
            length = end - start
            if length <= 0:
                continue
            mid = start + (length - 1) // 2
            order.append(mid)
            queue.append((start, mid))
            queue.append((mid + 1, end))
        return order

    if args.degree_allocation:
        # 1) permute columns by input‐degree
        deg_in = mat.sum(axis=0)
        sorted_in = np.argsort(-deg_in)
        pos_in = spatial_sort_order(No)
        col_perm = np.empty(No, dtype=int)
        for idx, old in enumerate(sorted_in):
            target = pos_in[idx] if idx < len(pos_in) else idx
            col_perm[target] = old
        col_perm = col_perm.astype(int)
        mat = mat[:, col_perm]

        # 2) permute rows by output‐degree if not last layer
        if not is_last_layer:
            deg_out = mat.sum(axis=1)
            sorted_out = np.argsort(-deg_out)
            pos_out = spatial_sort_order(Ni)
            row_perm = np.empty(Ni, dtype=int)
            for idx, old in enumerate(sorted_out):
                target = pos_out[idx] if idx < len(pos_out) else idx
                row_perm[target] = old
            row_perm = row_perm.astype(int)
            mat = mat[row_perm, :]

    mask = torch.from_numpy(mat.astype(np.int64))
    if transposed:
        mask = mask.t()
    return mask.to(w.device)


def create_QHI_sparse_scheduler(sparsity, W, args):
    # W: list of weight matrices [W0, W1, W2]
    # infer the four layer sizes A, B, C, D
    A = W[0].shape[1]
    B = W[0].shape[0]
    C = W[1].shape[0]
    D = W[2].shape[0]

    # map args.BHI_distr to quadpartite distr
    distr = 'random' if args.BHI_distr == 0 else 'community'

    # build all three bipartite masks at once
    x_DC, x_CB, x_BA, coords_A, coords_B, coords_C, coords_D = nPSO_quadpartite(
        A, B, C, D,
        sparsity,
        args.BHI_T,
        args.BHI_gamma,
        distr
    )

    # convert to torch masks matching W's devices
    mask0 = torch.LongTensor(x_BA).to(W[0].device)  # for W0 (B×A)
    mask1 = torch.LongTensor(x_CB).to(W[1].device)  # for W1 (C×B)
    mask2 = torch.LongTensor(x_DC).to(W[2].device)  # for W2 (D×C)

    return [mask0, mask1, mask2]




def generate_barabasi_alberta_graph(N, m):
    adj = np.zeros((N, N))
    if not isinstance(m, int):
        print("m is not an integer")
        m1 = int(m)
        m2 = int(m) + 1
        
        adj[:m2, :m2] = np.triu(np.ones((m2, m2)), k=1) + np.triu(np.ones((m2, m2)), k=1).T
        my_list = [m1] * int((N-m2) * (m2 - m)) + [m2] * int((N-m2) * (m-m1) + 1)
        random.shuffle(my_list)
        for i in range(m2, N):
            targets = np.arange(i)
            p_normalized = np.sum(adj[:i, :i], axis=1) / np.sum(np.sum(adj[:i, :i], axis=1))

            
            m_tmp = my_list[i-m2]
            idx = np.random.choice(targets, size=m_tmp, replace=False, p=p_normalized)
            adj[i, idx] = 1
            adj[idx, i] = 1
            
    return adj 

def create_ba_sparse(layer):
    m = (1- layer.sparsity) * layer.indim * layer.outdim / (layer.indim + layer.outdim)
    adj = generate_barabasi_alberta_graph(layer.indim + layer.outdim, m)
    nodes = list(range(layer.indim + layer.outdim))
    random.shuffle(nodes)
    
    layer_N = list(set(nodes[:layer.indim]))
    layer_M = list(set(nodes[layer.indim:]))

    adj = adj[layer_N+layer_M]
    adj = adj[:, layer_N+layer_M]
    
    adj = np.triu(adj, k=1)
    final_adj = adj[:layer.indim, layer.indim:]
    layer1_fru = np.array(adj[:layer.indim, :layer.indim].nonzero()).reshape(-1)
    layer2_fru = np.array(adj[layer.indim:, layer.indim:].nonzero()).reshape(-1)
    np.random.shuffle(layer1_fru)
    np.random.shuffle(layer2_fru)

    if len(layer1_fru) <= len(layer2_fru):
        # print("in")
        layer2_fru_flag = np.zeros_like(layer2_fru)
        for i in range(len(layer1_fru)):
            for j in range(len(layer2_fru)):
                if layer2_fru_flag[j] == 0:
                    if final_adj[layer1_fru[i], layer2_fru[j]]:
                        continue
                    else:
                        final_adj[layer1_fru[i], layer2_fru[j]] = 1
                        layer2_fru_flag[j] = 1
                        break
                else:
                    continue
             
        zero_indices = np.where(layer2_fru_flag == 0)[0]
        layer2_r = layer2_fru[zero_indices]
        for i in range(len(layer2_r)//2):
            node_degrees = np.sum(final_adj, axis=1)
            prob_distribution = node_degrees / np.sum(node_degrees)
            while True:
                target_node = np.random.choice(np.arange(layer.indim), size=1, replace=False, p=prob_distribution)
                if final_adj[target_node, layer2_r[i]] == 1:
                    continue
                else:
                    final_adj[target_node, layer2_r[i]] = 1
                    break
                
    elif len(layer1_fru) > len(layer2_fru):
        layer1_fru_flag = np.zeros_like(layer1_fru)
        for i in range(len(layer2_fru)):
            for j in range(len(layer1_fru)):
                if layer1_fru_flag[j] == 0:
                    if final_adj[layer1_fru[j], layer2_fru[i]]:
                        continue
                    else:
                        final_adj[layer1_fru[j], layer2_fru[i]] = 1
                        layer1_fru_flag[j] = 1
                        break
                else:
                    continue
        zero_indices = np.where(layer1_fru_flag == 0)[0]
        layer1_r = layer1_fru[zero_indices]
        for i in range(len(layer1_r)//2):
            node_degrees = np.sum(final_adj, axis=0)
            prob_distribution = node_degrees / np.sum(node_degrees)
            while True:
                target_node = np.random.choice(np.arange(layer.outdim), size=1, replace=False, p=prob_distribution)
                if final_adj[layer1_r[i], target_node] == 1:
                    continue
                else:
                    final_adj[layer1_r[i], target_node] = 1
                    break
    print(int(np.sum(final_adj)))
    layer.weight_mask = torch.Tensor(final_adj).to(layer.device)
    
def create_self_correlated_sparse(model, corr, dim, soft=False, noise=False):
    corr = sanitize_correlation_matrix(corr)
    
    if noise:
        corr += np.random.randn(corr.shape[0], corr.shape[1])
    for layer in model.sparse_layers:
        number_of_links = layer.n_params
        layer_scores = project_correlated_scores_to_shape(corr, layer.weight_mask.shape, dim)
        update_topology(layer, layer_scores, number_of_links, soft)
    
def update_topology(layer, corr, number_of_links, soft=False):
    adj = torch.zeros_like(torch.Tensor(corr))
    corr_flatten = torch.abs(torch.Tensor(corr).flatten())
    if soft:
        probabilities = corr_flatten / corr_flatten.sum()
        sampled_flat_indices = torch.multinomial(probabilities, number_of_links, replacement=False)
        adj = adj.reshape(-1)
        adj[sampled_flat_indices] = 1
        adj = adj.reshape(corr.shape[0], corr.shape[1])
    else:
        threshold = torch.abs(torch.sort(-torch.abs(corr_flatten))[0][number_of_links-1])
        corr = torch.Tensor(corr)
        adj[torch.abs(corr)>=threshold]=1
        adj[torch.abs(corr)<threshold]=0

    layer.weight_mask = adj.to(layer.device)


def create_self_correlated_scheduler(model, corr, dim):
    corr = sanitize_correlation_matrix(corr)
    for layer in model.sparse_layers:
        number_of_links = layer.n_params
        layer_scores = project_correlated_scores_to_shape(corr, layer.weight_mask.shape, dim)
        update_topology(layer, layer_scores, number_of_links)

def update_topology_scheduler(w, corr, number_of_links):
    adj = torch.zeros_like(torch.Tensor(corr))
    corr_flatten = torch.abs(torch.Tensor(corr).flatten())
    
    threshold = torch.abs(torch.sort(-torch.abs(corr_flatten))[0][number_of_links])
    corr = torch.Tensor(corr)
    adj[torch.abs(corr)>=threshold]=1
    adj[torch.abs(corr)<threshold]=0
    # print(number_of_links)
    # print(torch.sum(adj))
    return adj.to(w.device)

def update_topology_scheduler_soft(w, corr, number_of_links):
    corr = torch.Tensor(corr)
    adj = torch.zeros_like(corr)
    corr_abs = torch.abs(corr)
    corr_flatten = corr_abs.flatten()
    probabilities = corr_flatten / corr_flatten.sum()
    sampled_indices = torch.multinomial(probabilities, number_of_links, replacement=False)
    adj_flatten = adj.flatten()
    adj_flatten[sampled_indices] = 1
    return adj_flatten.view(corr.shape).to(w.device)