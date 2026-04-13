import argparse
import ast
from sklearn.mixture import GaussianMixture
import torch
import numpy as np
import random
import csv
import os
from model import dense_mlp
import sys
import os 
from load_data import load_data_mlp, load_data_cnn
import torch.optim as optim
from scipy.io import loadmat, savemat
import time
from Train_and_Test import Train, Test
import random
import torch.nn.functional as F
import types
import wandb
from sparse_topology_initialization import create_sparse_topological_initialization
from torch.optim.lr_scheduler import _LRScheduler
from dst_scheduler import DSTScheduler
import math
from torch.utils.data import DataLoader, random_split

class WarmUpLR(_LRScheduler):
    """warmup_training learning rate scheduler
    Args:
        optimizer: optimzier(e.g. SGD)
        total_iters: totoal_iters of warmup phase
    """
    def __init__(self, optimizer, total_iters, last_epoch=-1):

        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """we will use the first m batches, and set the learning
        rate to base_lr * m / total_iters
        """
        return [base_lr * self.last_epoch / (self.total_iters + 1e-8) for base_lr in self.base_lrs]

class metrics(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.loss = []
        self.top1 = []
        self.top5 = []
        self.layer1_overlap_rate = []
        self.layer2_overlap_rate = []
        self.layer3_overlap_rate = []

    def update(self, loss, top1, top5):
        self.loss.append(loss)
        self.top1.append(top1)
        self.top5.append(top5)



def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def args():
    parser = argparse.ArgumentParser()
    # normal training arguments
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--dataset", type=str, default="MNIST")
    parser.add_argument("--network_structure", type=str, default="mlp")
    parser.add_argument("--cnn_structure", type=str, default = "D")
    parser.add_argument("--cuda_device", type=int, default="0")
    parser.add_argument("--check_exist", action="store_true", help="checking the experiments whether has been done or not")
    parser.add_argument("--dropout", type=float, default=0, help="dropout rate")
    parser.add_argument("--optimizer", type=str, default="sgd", help="adam, sgd...")
    parser.add_argument("--weight_decay", type=float, default=0.0005, help="weight_decay")
    
    
    # sparse training arguments
    # parser.add_argument("--epsilon", type=float, default=0.0, help="give the sparsity to each layer by ER")
    parser.add_argument("--sparsity", type=float, default=0.99, help="directly give the sparsity to each layer")
    parser.add_argument("--update_interval", type=int, default=1, help="the number of intervals for topology evolution")
    parser.add_argument("--zeta", type=float, default=0.3, help="the fraction of removal and regrown links")
    parser.add_argument("--adaptive_zeta", action="store_true", help="add this augment to make the zeta reducing across the epochs")
    parser.add_argument("--remove_method", type=str, default="weight_magnitude", help="how to remove links, Magnitude or MEST")
    parser.add_argument("--regrow_method", type=str, default="random", help="how to regrow new links. "
                                                                            "Including: random, gradient, CH3_L3p_soft, CH3_L3n_soft, CH2_L3n_soft, iCH2_L3n_soft")
    parser.add_argument("--init_mode", type=str, default="kaiming", help="how to initialize the weights of the model."
                                                                         "Including: kaiming, swi")
    parser.add_argument("--chain_removal", action="store_true", help="use forward removal and backward removal")
    parser.add_argument("--self_correlated_sparse", action="store_true")
    parser.add_argument("--soft_self_correlated_sparse", action="store_true")
    parser.add_argument("--dim", type=int, default=1)
    parser.add_argument("--dimension", type=int, default=0)
    parser.add_argument("--WS", action="store_true")
    parser.add_argument("--static_topo", action="store_true")
    parser.add_argument("--DNM", action="store_true")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--BA", action="store_true")
    parser.add_argument("--random_rewiring", type=float, default=1.0)
    parser.add_argument("--M", type=int, help="number of dendrites")
    parser.add_argument("--M_dist", type=str, help="Distribution of the number of dendrites among neurons", choices=["fixed", "gaussian", "uniform", "spatial_gaussian", "spatial_inversegaussian"], default="fixed")
    parser.add_argument("--gamma", type=float, help="dendritic spreading parameter")
    parser.add_argument("--gamma_dist", type=str, default = "fixed", choices=["fixed", "gaussian", "uniform", "spatial_gaussian", "spatial_inversegaussian"])
    parser.add_argument("--degree_dist", type=str, default = "fixed", choices=["fixed", "gaussian", "uniform", "spatial_gaussian", "spatial_inversegaussian"])
    parser.add_argument("--synaptic_dist", type=str, help="distribution of the nodes in the synapses", default="fixed", choices=["fixed", "gaussian", "uniform", "spatial_gaussian", "spatial_inversegaussian"])
    parser.add_argument("--soma_layer", type=float, default=1.0)
    parser.add_argument("--BHI", action="store_true", help="Bipartite Hyperbolic Initialisation")
    parser.add_argument("--CWS", action="store_true", help="Cannistraci Watts Strogatz")
    parser.add_argument("--WS1", action="store_true", help="First variation of WS initialisation")
    parser.add_argument("--WS2", action="store_true", help="Second variation of WS initialisation")
    parser.add_argument("--WS3", action="store_true", help="Third variation of WS initialisation")    
    parser.add_argument("--ramanujan", action="store_true", help="using ramanujan initialization")
    parser.add_argument("--delta", type=float, help="δ locality parameter for the BRF model (0 ≤ δ ≤ 1)")
    parser.add_argument("--SNIP", action="store_true", help="using SNIP at initialization")
    parser.add_argument("--delta_dist", type=str, help="distribution of δ over the neurons", default="fixed")
    parser.add_argument("--sigma_x", type=float, help="standard deviation over the x")
    parser.add_argument("--sigma_y", type=float, help="standard deviation over the y")
    parser.add_argument("--rho", type=float, help="correlation")
    parser.add_argument("--QHI", action="store_true", help="General Hyperbolic Initialisation")
    parser.add_argument("--BHI_T", type=float, default=0.0, help="nPSO temperature. If 0: purely greedy by hyperbolic distance; >0: probabilistic sampling.")
    parser.add_argument("--BHI_gamma", type=float, default=2.0, help="Power-law exponent gamma controlling the radial coordinate dynamics in nPSO.") 
    parser.add_argument("--BHI_distr", type=int, default=0, help=(    
        "angular coordinate distribution:"
        "  0                uniform on [0,2π) (PSO model)"
        "  C>0              integer # of equidistant GaussianMixture components"
        "  GaussianMixture  sklearn GaussianMixture object for custom GM"
        "  (angles, probs, centers)  3-tuple of lists for fully custom mixture"
        )
    )
    parser.add_argument("--rewire_mode", type=str, choices=["none", "uniform", "random"], default="none", help=(
        "Optional bipartite rewiring after nPSO wiring: "
        "'none' = keep original edges; "
        "'uniform' = redistribute B-endpoint degrees as evenly as possible; "
        "'random' = reassign B endpoints at random (preserving A-degrees)."
        )
    )
    parser.add_argument("--degree_allocation", action="store_true", help= "Enable the spatial-sorting degree allocation strategy: for each bipartite block, compute each neuron's degree and then reorder them so that the highest-degree neuron sits at the center, the next two occupy the centers of the two halves, the next four the centers of the four quarters, and so on. For the third sandwich only the input side is sorted (the final output layer remains unconstrained).")
    parser.add_argument("--no_log", action="store_true")
    parser.add_argument("--linearlr", action="store_true")
    parser.add_argument('--milestone', type=int, nargs='+', default=[60, 120, 160],
                        help='Decrease learning rate at these epochs.')
    parser.add_argument("--iterative_warmup_steps", type=int, default=0)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--discretelr", action="store_true")
    parser.add_argument("--end_factor", type=float, default=0.01)
    parser.add_argument("--T_decay", type=str, default="no_decay", choices=["no_decay", "linear"], help="decay the temperature of the sampling")
    parser.add_argument("--decay_factor", type=float, default=0.9, help="decay epochs of the learning rate")
    parser.add_argument("--dst_scheduler",action="store_true", help="use the dst scheduler")
    parser.add_argument("--itop", action="store_true", help="use the itop logger")
    parser.add_argument("--EM_S", action="store_true")
    parser.add_argument("--early_stop", action="store_true")
    parser.add_argument("--early_stop_thre", type=float, default=0.9)
    parser.add_argument("--remove_fraction", type=float, default=0.1)
    parser.add_argument("--record_anp", action="store_true")
    parser.add_argument("--method", type=str, default="", help="the method name of the experiment")
    parser.add_argument("--old_version", action="store_true")
    parser.add_argument("--history_weights", action="store_true")
    parser.add_argument("--new_history_weights", action="store_true", help="save the weights of the model after each evolutionary epoch")
    parser.add_argument("--tiedrank", action="store_true")
    parser.add_argument("--remove_start_T", type=float, help="set the initial value of delta", default=1)
    parser.add_argument("--alpha_max", type=float, help="maximum alpha value for soft removal", default=1)
    parser.add_argument("--alpha_min", type=float, help="minimum alpha value for soft removal", default=1)
    parser.add_argument("--remove_end_T", type=float, help="set the final value of delta", default = 0.1111)
    parser.add_argument("--regrow_start_T", type=float, help="set the initial value of delta", default=1)
    parser.add_argument("--regrow_end_T", type=float, help="set the final value of delta", default = 1)
    parser.add_argument("--factor", type=float, default=0.01)
    parser.add_argument("--ssam", action="store_true")
    parser.add_argument("--regrow_function", type=str, help="varies alpha according to some function", choices=["linear", "sigmoid", "tempering_hard", "tempering_strength", "piecewise_constant_linear", "piecewise_constant_abrupt", "decreasing_step", "fixed_height_step", "wave", "decaying_wave", "cosine_annealing_wr"], default = "linear")
    parser.add_argument("--regrow_k", type=float, help="constant that regulates the sigmoid functions's steepness", default = 1)
    parser.add_argument("--remove_function", type=str, help="varies alpha according to some function", choices=["linear", "sigmoid", "tempering_hard", "tempering_strength", "piecewise_constant_linear", "piecewise_constant_abrupt", "decreasing_step", "fixed_height_step", "wave", "decaying_wave", "cosine_annealing_wr"], default = "linear")
    parser.add_argument("--remove_k", type=float, help="constant that regulates the sigmoid functions's steepness", default = 1)
    parser.add_argument("--granet", action="store_true")
    parser.add_argument("--granet_init_sparsity", type=float, default=0.5)
    parser.add_argument("--granet_init_epoch", type=int, default=0)
    parser.add_argument("--gmp", action="store_true")
    parser.add_argument("--pruning_scheduler", type=str, default="none", help="none, linear, granet, s_shape")
    parser.add_argument("--pruning_method", type=str, default="none", help="ri, weight_magnitude, MEST")
    parser.add_argument("--sparsity_distribution", type=str, default="uniform", help="uniform, non-uniform")
    parser.add_argument("--lambda_modulation", action="store_true")
    parser.add_argument("--ich_beta", type=float, default=1.0, help="beta parameter for the input-aware CHTs. Must take values betwween 0 and 1 (included). Beta=1 is equivalent to scoring with CH, beta=0 is equivalent to purely score with the magnitude of post-synaptic neuron's activations.")
    parser.add_argument("--ich_beta_start", type=float, help="beta parameter for the input-aware CHTs. Must take values betwween 0 and 1 (included). Beta=1 is equivalent to scoring with CH, beta=0 is equivalent to purely score with the magnitude of post-synaptic neuron's activations.")
    parser.add_argument("--ich_beta_end", type=float, help="beta parameter for the input-aware CHTs. Must take values betwween 0 and 1 (included). Beta=1 is equivalent to scoring with CH, beta=0 is equivalent to purely score with the magnitude of post-synaptic neuron's activations.")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--npdst", action="store_true", help="Neural Pathway Dynamic Sparse Training method")
    parser.add_argument('--path_selection_method', type=str, default='deterministic', choices=['deterministic', 'soft'], help='Method for selecting paths to prune/regrow.')
    parser.add_argument("--degree_std", type=float, default=2.0)
    parser.add_argument("--M_std", type=float, default=0.14)
    parser.add_argument("--gamma_std", type=float, default=0.05)
    parser.add_argument("--synaptic_std", type=float, default=0.1)
    parser.add_argument("--save_new", action="store_true", help="save the new grown weights")
    parser.add_argument("--saving_steps", type=int, default=1, help="the ratio of saving the new grown weights")
    parser.add_argument("--pruning_T_end", type=int, default=None, help="the end step of pruning scheduler")
    parser.add_argument("--adaptive_shield", action="store_true", help="use adaptive shield for the new links")
    parser.add_argument("--shield_threshold", type=float, default=None, help="the threshold of the shield")
    parser.add_argument("--shield_ratio", type=float, default=None, help="the ratio of the shield")
    parser.add_argument("--shield_strategy", type=str, default=None, help="the strategy of the shield: co_variance, gradient")
    parser.add_argument("--radix", action="store_true", help="using radix at initialization")
    parser.add_argument("--shield_sample" , action="store_true", help="sample the shield")
    parser.add_argument("--activation", type=str, default="relu", help="the activation function of the model")
    parser.add_argument(
        "--activation_integration_method",
        type=str,
        default="product",
        choices=["product", "sum", "convex", "harmonic", "rank"],
        help="How to integrate CH score with activation in ICH: product (CH^beta * act^(1-beta)), sum (CH^beta + act^(1-beta)), convex (beta*CH + (1-beta)*act), harmonic (harmonic mean), rank (rank-fusion)."
    )
    parser.add_argument(
        "--activation_score_mode",
        type=str,
        default="post",
        choices=["post", "prepost", "prepre"],
        help="How to build the activation term for ICH. 'post' uses only post-synaptic RMS activations (broadcast across inputs). 'prepost' uses outer product of post- and pre-synaptic RMS activations. 'prepre' uses edge-wise co-activation via dot-product of post-nonlinearity signals."
    )
    parser.add_argument("--mirrored", action="store_true", help="mirrored topology for DNM initialization")
    parser.add_argument("--mode", type=str, default="wrapped", choices=["bounded", "wrapped"], help="wrap-around or bounded dendrites")
    parser.add_argument("--val_size", type=float, default=1000, help="fraction of training data to use for validation")
    parser.add_argument("--dense_equivalent", action="store_true", help="Train a dense network with equivalent parameter count to the sparse model")
    return parser.parse_args()


def train_model(seed, device, args):

    setup_seed(seed)
    print(args)
    
    save_path_parts = [
        args.network_structure,
        args.dataset,
        f"s_{seed}_lr_{args.learning_rate}_e_{args.epochs}_vs_{args.val_size}_",
        f"s_{args.sparsity}_i_{args.update_interval}_z_{args.zeta}_df_{args.decay_factor}",
    ]
    if not args.method:
        if args.npdst:
            save_path_parts.append(f"NPDST_removefraction_{args.remove_fraction}_pathdist_{args.path_selection_method}")
        if args.adaptive_zeta:
            save_path_parts.append("az_")
        if args.init_mode == "swi":
            save_path_parts.append("swi_")
        if args.init_mode == "kaiming":
            save_path_parts.append("kaiming_")

        if args.self_correlated_sparse:
            save_path_parts.append("scs_")
        
        if args.soft_self_correlated_sparse:
            save_path_parts.append("sscs_")

        if args.WS:
            save_path_parts.append(f"random_rewiring_{args.random_rewiring}_")
        
        if args.BA:
            save_path_parts.append(f"BA_")

        if args.DNM:
            save_path_parts.append(f"degreedist_{args.degree_dist}/M_{args.M}_Mdist_{args.M_dist}/gamma_{args.gamma}_gammadist_{args.gamma_dist}/synapticdist_{args.synaptic_dist}_")
            save_path_parts.append(f"{args.mode}_")
        if args.dense_equivalent:
            save_path_parts.append(f"denseequivalent_")
        if args.soma_layer != 1.0:
            save_path_parts.append(f"somalayer_{args.soma_layer}")
        if args.mirrored:
            save_path_parts.append("mirrored_")
        
        if args.cross:
            save_path_parts.append(f"cross_{args.random_rewiring}")
        
        if args.BHI:
            save_path_parts.append(f"BHI_T_{args.BHI_T}/gamma_{args.BHI_gamma}_dist_{args.BHI_distr}/rm_{args.rewire_mode}_")
            if args.degree_allocation:
                save_path_parts.append(f"degree_allocation_")

        if args.QHI:
            save_path_parts.append(f"QHI_T_{args.BHI_T}/gamma_{args.BHI_gamma}_dist_{args.BHI_distr}_")
            if args.degree_allocation:
                save_path_parts.append(f"degree_allocation_")
        
        if args.CWS:
            save_path_parts.append(f"CWS_sigmax_{args.sigma_x}/sigmay_{args.sigma_y}_rho_{args.rho}_random_rewiring_{args.random_rewiring}_")

        if args.WS1:
            save_path_parts.append(f"WS1_deltadist_{args.delta_dist}_delta_{args.delta}_random_rewiring_{args.random_rewiring}_")

        if args.WS2:
            save_path_parts.append(f"WS2_deltadist_{args.delta_dist}_delta_{args.delta}_random_rewiring_{args.random_rewiring}_")

        if args.WS3:
            save_path_parts.append(f"WS3_deltadist_{args.delta_dist}_delta_{args.delta}_degreedist_{args.degree_dist}")

        if args.ramanujan:
            save_path_parts.append(f"ramanujan")

        if args.SNIP:
            save_path_parts.append("SNIP")

        if args.radix:
            save_path_parts.append("radix")

        if args.chain_removal:
            save_path_parts.append("chain_")

        if args.early_stop:
            save_path_parts.append("es_")
        
        if args.remove_method.split("_")[-1] == "soft":
            save_path_parts.append(f"{args.T_decay}_")
    
        if args.remove_start_T != args.remove_end_T:
            save_path_parts.append(f"remove_st_{args.remove_start_T}_et_{args.remove_end_T}_{args.remove_function}")

        if args.regrow_start_T != args.regrow_end_T:
            save_path_parts.append(f"regrow_st_{args.regrow_start_T}_et_{args.regrow_end_T}_{args.regrow_function}")
        
        if args.remove_function == "sigmoid":
            save_path_parts.append(f"remove_k_{args.remove_k}")

        if args.regrow_function == "sigmoid":
            save_path_parts.append(f"regrow_k_{args.regrow_k}")

        # Adding fixed parts
        save_path_parts.append(f"d_{args.dim}_")
        if "ich" in args.regrow_method.lower():
            save_path_parts.append(f"aim_{args.activation_integration_method}")
        save_path_parts.append(f"dist_{args.sparsity_distribution}_")
        if args.history_weights:
            save_path_parts.append("hw_")
        if args.new_history_weights:
            save_path_parts.append("new_hw_")
        if args.gmp:
            save_path_parts.append(f"gmp_{args.granet_init_sparsity}_{args.pruning_scheduler}_{args.pruning_method}_")
            if args.pruning_scheduler=="s_shape":
                save_path_parts.append(f"k_{args.k}")
        elif args.regrow_method == "fc":
            save_path_parts.append(f"fc_")
        else:
            if args.granet:
                save_path_parts.append(f"granet_{args.granet_init_sparsity}_{args.pruning_scheduler}_{args.pruning_method}_")
                if args.pruning_scheduler=="s_shape":
                    save_path_parts.append(f"k_{args.k}")
            elif args.adaptive_zeta:
                save_path_parts.append("az_")
            elif args.EM_S:
                save_path_parts.append("EM_S_")
        if args.static_topo:
             save_path_parts.append("static")
        if args.remove_method == "riwm" or args.pruning_method == "riwm":
            save_path_parts.append(f"alphamax_{args.alpha_max}_alphamin_{args.alpha_min}")
        save_path_parts.append(f"{args.regrow_method}_{args.remove_method}")
        if "ich" in args.regrow_method.lower():
            if (hasattr(args, 'ich_beta_start') and args.ich_beta_start is not None and
                hasattr(args, 'ich_beta_end') and args.ich_beta_end is not None):
                save_path_parts.append(f"ichbeta_start_{args.ich_beta_start}_end_{args.ich_beta_end}")
            else:
                save_path_parts.append(f"ichbeta_{args.ich_beta}")
            save_path_parts.append(f"aim_{args.activation_integration_method}")
            save_path_parts.append(f"asm_{args.activation_score_mode}")
        if args.ssam:
            print("Using SSAM!!!!")
            save_path_parts.append("ssam_")
        # Joining all parts together to form the save path
        if args.lambda_modulation:
            save_path_parts.append("lambda_modulation_")
        save_path = "/".join(save_path_parts) + "/"
    else:
        if args.npdst:
            save_path_parts.append(f"NPDST_removefraction_{args.remove_fraction}_pathdist_{args.path_selection_method}")
        if args.self_correlated_sparse:
            save_path_parts.append("scs_")
        if args.soft_self_correlated_sparse:
            save_path_parts.append("sscs_")
        if args.WS:
            save_path_parts.append(f"random_rewiring_{args.random_rewiring}_")
        if args.BA:
            save_path_parts.append(f"BA_")
        if args.DNM:
            save_path_parts.append(f"degreedist_{args.degree_dist}/M_{args.M}_Mdist_{args.M_dist}/gamma_{args.gamma}_gammadist_{args.gamma_dist}/synapticdist_{args.synaptic_dist}_")
            save_path_parts.append(f"{args.mode}_")
        if args.dense_equivalent:
            save_path_parts.append(f"denseequivalent_")
        if args.soma_layer != 1.0:
            save_path_parts.append(f"somalayer_{args.soma_layer}")
        if args.mirrored:
            save_path_parts.append("mirrored_")
        if args.cross:
            save_path_parts.append(f"cross_{args.random_rewiring}")
        if args.BHI:
            save_path_parts.append(f"T_{args.BHI_T}/gamma_{args.BHI_gamma}_dist_{args.BHI_distr}/rm_{args.rewire_mode}_")
            if args.degree_allocation:
                save_path_parts.append(f"degree_allocation_")

        if args.QHI:
            save_path_parts.append(f"QHI_T_{args.BHI_T}/gamma_{args.BHI_gamma}_dist_{args.BHI_distr}_")
            if args.degree_allocationH:
                save_path_parts.append(f"degree_allocation_")

        if args.CWS:
            save_path_parts.append(f"CWS_sigmax_{args.sigma_x}/sigmay_{args.sigma_y}_rho_{args.rho}_random_rewiring_{args.random_rewiring}_")

        if args.WS1:
            save_path_parts.append(f"WS1_deltadist_{args.delta_dist}_delta_{args.delta}_random_rewiring_{args.random_rewiring}_")

        if args.EM_S:
            save_path_parts.append("EM_S_")

        if args.remove_start_T != args.remove_end_T:
            save_path_parts.append(f"remove_st_{args.remove_start_T}_et_{args.remove_end_T}_{args.remove_function}")

        if args.regrow_start_T != args.regrow_end_T:
            save_path_parts.append(f"regrow_st_{args.regrow_start_T}_et_{args.regrow_end_T}_{args.regrow_function}")
            
        if args.remove_function == "sigmoid":
            save_path_parts.append(f"remove_k_{args.remove_k}")

        if args.regrow_function == "sigmoid":
            save_path_parts.append(f"regrow_k_{args.regrow_k}")

        save_path_parts.append(f"d_{args.dim}_")
        if args.gmp:
            save_path_parts.append(f"gmp_{args.granet_init_sparsity}_{args.pruning_scheduler}_{args.pruning_method}_")
            if args.pruning_scheduler=="s_shape":
                save_path_parts.append(f"k_{args.k}")
        elif args.regrow_method == "fc":
            save_path_parts.append(f"fc_")
            save_path = "/".join(save_path_parts) +  f"/{args.method}_{args.regrow_method}/"
        else:
        
            if args.adaptive_zeta:
                save_path_parts.append("az_")
            elif args.EM_S:
                save_path_parts.append("EM_S_")

            elif args.granet:
                save_path_parts.append(f"granet_{args.granet_init_sparsity}_{args.pruning_scheduler}_{args.pruning_method}_")
                if args.pruning_scheduler=="s_shape":
                    save_path_parts.append(f"k_{args.k}")

            save_path_parts.append(f"remove_st_{args.remove_start_T}_et_{args.remove_end_T}")

            save_path_parts.append(f"regrow_st_{args.regrow_start_T}_et_{args.regrow_end_T}")

        if args.static_topo:
             save_path_parts.append("static")
       
        if args.remove_method == "riwm" or args.pruning_method == "riwm":
            save_path_parts.append(f"alphamax_{args.alpha_max}_alphamin_{args.alpha_min}")

            if args.remove_method == "MEST" or args.remove_method == "history_gradient":
                save_path = "/".join(save_path_parts) +  f"/{args.method}_{args.regrow_method}_{args.remove_method}_{args.factor}/"
            else:
                save_path = "/".join(save_path_parts) +  f"/{args.method}_{args.regrow_method}_{args.remove_method}/"
        if args.ssam:
            print("Using SSAM!!!!")
            save_path += "ssam_/"

        if args.lambda_modulation:
            save_path += "lambda_modulation_"


    print("Save path is:", save_path)
    
    os.makedirs(save_path, exist_ok=True)

    if args.check_exist:
        if os.path.exists(save_path + "res.mat"):
            print("This simulation has already finished!!!!")
            return

    run_name = save_path
    run = wandb.init(
        # Set the project where this run will be logged
        project="{0}_{1}".format(args.dataset, args.network_structure),
        name=run_name + args.regrow_method,
        # Track hyperparameters and run metadata
        config=vars(args),
        mode="disabled" if args.no_log else "online",
    )

    if args.network_structure == "mlp":
        full_train_loader, test_loader, indim, outdim, hiddim = load_data_mlp(args)

        if args.dense_equivalent:
            print(">>> Calculating Dense Equivalent Architecture...")
            
            # 1. Calculate Total Parameters in the Sparse Baseline
            # Assuming hiddim is a list like [1586, 1586, 1586]
            orig_h = hiddim[0] 
            density = 1 - args.sparsity
            
            # Sparse Layers: (Input -> H1) + (H1 -> H2) + (H2 -> H3)
            # Dense Layer: (H3 -> Output)
            sparse_layer_params = (indim * orig_h) + (orig_h * orig_h) + (orig_h * orig_h)
            dense_layer_params = (orig_h * outdim)
            
            total_active_params = (sparse_layer_params * density) + dense_layer_params
            
            # 2. Solve Quadratic Equation for new dense hidden dim 'x'
            # 2x^2 + (indim + outdim)x - total_active_params = 0
            a = 2
            b = indim + outdim
            c = -total_active_params
            
            delta = b**2 - 4*a*c
            new_h = int((-b + math.sqrt(delta)) / (2*a))
            
            print(f"Original Hidden: {orig_h} | Sparsity: {args.sparsity}")
            print(f"Target Parameter Count: {int(total_active_params)}")
            print(f"New Dense Hidden Dimension: {new_h}")
            
            # 3. Apply new dimensions and disable sparse scheduler
            hiddim = [new_h, new_h, new_h]
            args.dst_scheduler = False  # Ensure we don't prune the dense equivalent
            args.static_topo = True     # Treat as static

        model = dense_mlp(indim, hiddim, outdim, args).to(device)
        # Save pre-training neuron weight plots (epoch 1 before training)


    full_train_dataset = full_train_loader.dataset
    val_size = int(args.val_size)
    train_size = len(full_train_dataset) - val_size
    
    print(f"Splitting Data: {train_size} Training, {val_size} Validation, {len(test_loader.dataset)} Test")
    
    train_subset, val_subset = random_split(
        full_train_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(seed)
    )

    # Create new Loaders
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    if args.adaptive_zeta or args.EM_S:
        T_end = args.epochs * 0.75
    else:
        T_end = args.epochs
        # print(model)

    if args.old_version:
        T_end = args.epochs
    # optimizer
    optimizer = optim.SGD(model.parameters(), lr = args.learning_rate, momentum = 0.9, weight_decay=args.weight_decay)
    if args.linearlr:
        train_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1, end_factor=args.end_factor, total_iters=int(args.epochs * args.decay_factor))
    elif args.discretelr:
        train_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestone, gamma=0.2) #learning rate decay
        
    if args.warmup:
        iter_per_epoch = len(train_loader)
        warmup_scheduler = WarmUpLR(optimizer, iter_per_epoch)
    else:
        warmup_scheduler = None

    if args.dst_scheduler:
        if args.granet or args.gmp:
            dense_alloc = 1 - args.granet_init_sparsity
        else:
            dense_alloc = 1 - args.sparsity

        if args.static_topo:
            pruner = DSTScheduler(model, optimizer, dense_allocation=dense_alloc, alpha=args.zeta, delta=args.update_interval * len(train_loader), sparsity_distribution=args.sparsity_distribution, static_topo=True, T_end=T_end* len(train_loader), ignore_linear_layers=False, grad_accumulation_n=1, args=args)
        else:
            pruner = DSTScheduler(model, optimizer, dense_allocation=dense_alloc, alpha=args.zeta, delta=args.update_interval * len(train_loader), sparsity_distribution=args.sparsity_distribution, static_topo=False, T_end=T_end* len(train_loader), ignore_linear_layers=False, grad_accumulation_n=1, args=args)
    else:
        pruner = None
        
    m = metrics()
    itop_rates = []
    anp_rates = []
    
    history = {
        'train_acc': [],
        'val_acc': [],
        'test_acc': [],
        'train_loss': [],
        'val_loss': []
    }
        
    best_val_acc = 0.0 
    best_epoch = 0

    for epoch in range(args.epochs):
        anp_rate = 1.0
        itop_rate = 0.0
        
        # Train on the new smaller Train Split
        Train(args, model, device, train_loader, optimizer, epoch, warmup_scheduler, pruner)
        
        print("Evaluating Train Set...")
        train_top1, _, train_loss = Test(model, device, train_loader)
        
        print("Evaluating Validation Set...")
        val_top1, _, val_loss = Test(model, device, val_loader)
        
        print("Evaluating Test Set (Monitoring only)...")
        test_top1, _, _ = Test(model, device, test_loader)

        # C. Store in history
        history['train_acc'].append(train_top1)
        history['val_acc'].append(val_top1)
        history['test_acc'].append(test_top1)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # Now this line will work because best_val_acc equals 0.0 on the first run
        if val_top1 > best_val_acc:
            if (not args.EM_S and not args.granet) or epoch > args.epochs * 0.75:
                best_val_acc = val_top1
                best_epoch = epoch
                torch.save(model.state_dict(), save_path + 'best_model.pth')
                print(f"--> New Best Validation Model Saved! Acc: {best_val_acc:.2f}%")
    
        if args.discretelr:
            train_scheduler.step(epoch)
        elif args.linearlr:
            train_scheduler.step()
        

        # print(optimizer.param_groups[0]['lr']
        for param_group in optimizer.param_groups:
            current_lr = param_group['lr']
            print("Current learning rate is:", current_lr)
        

        if args.itop:
            for l in range(len(pruner.record_mask)):
                itop_rate += (torch.sum(pruner.record_mask[l]) / pruner.record_mask[l].numel())/len(pruner.record_mask)
            itop_rates.append(itop_rate.item())

        if args.record_anp:
            # record the active neuron post-training rate
            active_neurons = 0
            total_neurons = 0
            for l, mask in enumerate(pruner.backward_masks):
                active_neurons += torch.sum(torch.sum(mask, dim=0) > 0)
                total_neurons += mask.shape[1]

            active_neurons += torch.sum(torch.sum(mask, dim=1) > 0)
            total_neurons += mask.shape[0]
            anp_rate = active_neurons / total_neurons
            anp_rates.append(anp_rate.item())
            print("Active neurons percentage is:", anp_rate.item())

        wandb.log({
            "train_acc": train_top1, "val_acc": val_top1, "test_acc": test_top1,
            "train_loss": train_loss, "val_loss": val_loss
        })
    
    print(f"Training finished. Loading Best Model from Epoch {best_epoch} (Val Acc: {best_val_acc:.2f})...")
    model.load_state_dict(torch.load(save_path + 'best_model.pth'))
    
    # Run one final test on the loaded best weights
    final_test_acc, _, _ = Test(model, device, test_loader)
    final_train_acc, _, _ = Test(model, device, train_loader) # Re-calc for consistency

    results_row = [
        args.dataset, seed, args.network_structure, args.learning_rate, args.batch_size, 
        args.sparsity, args.mode, args.M, args.M_dist, args.degree_dist, args.gamma, 
        args.gamma_dist, args.synaptic_dist, args.random_rewiring,
        f"{final_train_acc:.2f}", 
        f"{best_val_acc:.2f}", 
        f"{final_test_acc:.2f}"
    ]
    unique_filename = f"{save_path}_bs_{args.batch_size}.txt"
    full_file_path = os.path.join("results_raw", unique_filename)

    # 2. Extract the directory part of that path
    output_dir = os.path.dirname(full_file_path)

    # 3. Create the deep directory structure recursively
    os.makedirs(output_dir, exist_ok=True)
    
    # 4. Now it is safe to open/write the file
    with open(full_file_path, 'w') as f:
        f.write(",".join(map(str, results_row)) + "\n")
        
    print(f"Results saved to {full_file_path}")
    
    # --- FIX ENDS HERE ---

    history['itop_rate'] = itop_rates
    history['anp_rate'] = anp_rates
    
    # Note: You might also need to ensure the directory for 'res.mat' exists
    # relying on save_path, which might not be created if you are running 
    # specific arguments that didn't trigger the earlier os.makedirs calls.
    # To be safe, ensure the dir exists for save_path too:
    os.makedirs(os.path.dirname(save_path + "res.mat"), exist_ok=True)
    savemat(save_path + "res.mat", history)



if __name__ == '__main__':
    args = args()
    print(args.cuda_device)
    torch.cuda.set_device(args.cuda_device)
    device = "cuda:" + str(args.cuda_device)
    
    print("using GPU: ", torch.cuda.get_device_name())  
    train_model(args.seed, device, args)