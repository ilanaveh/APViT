"""
27/1/26
Based on train.py
"""

import argparse
import copy
import os
import os.path as osp
import time
import random

import numpy as np
import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.runner import get_dist_info, init_dist

from mmcls import __version__
from mmcls.apis import set_random_seed, train_model
from mmcls.datasets import build_dataset
from mmcls.models import build_classifier
from mmcls.utils import collect_env, get_root_logger

from utils import pretty_text


def parse_args():
    parser = argparse.ArgumentParser(description='Train a model')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work_dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume_from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=25235, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='arguments in dict')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--suf', type=str, default='')

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def freeze_bn_statistics(module, inputs):
    for layer in module.modules():
        if isinstance(layer, (
                torch.nn.BatchNorm1d,
                torch.nn.BatchNorm2d,
                torch.nn.BatchNorm3d,
                torch.nn.SyncBatchNorm,
        )):
            layer.eval()


def main():
    args = parse_args()
    print(args)

    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    suf = f'_{args.suf}' if bool(args.suf) else ''

    model_name = osp.splitext(osp.basename(args.config))[0] + suf
    print("=" * 60)
    print(model_name)
    print("=" * 60)

    print("samples_per_gpu:", cfg.data.samples_per_gpu)

    if 'pretrained' in cfg.model.extractor and bool(cfg.model.extractor.pretrained):
        print(f"Student EXTRACTOR checkpoint will be loaded from: "
              f"{cfg.model.extractor.pretrained.split('code/')[1].split('/checkpoint')[0]}")
    else:
        print("Student EXTRACTOR is not pretrained.")

    if 'pretrained' in cfg.model.vit and bool(cfg.model.vit.pretrained):
        print(f"Student VIT checkpoint will be loaded from: "
              f"{cfg.model.vit.pretrained.split('code/')[1].split('/best_checkpoint')[0]}")
    else:
        print("Student VIT is not pretrained.")

    if 'pretrained' in cfg.tchr_model.extractor and bool(cfg.model.extractor.pretrained):
        split_by = '/checkpoint' if '/checkpoint' in cfg.tchr_model.extractor.pretrained else '/backbone'
        print(f"Teacher EXTRACTOR checkpoint will be loaded from: "
              f"{cfg.tchr_model.extractor.pretrained.split('code/')[1].split(split_by)[0]}")
    else:
        print("Teacher EXTRACTOR is not pretrained.")

    if 'pretrained' in cfg.tchr_model.vit and bool(cfg.model.vit.pretrained):
        print(f"Teacher VIT checkpoint will be loaded from: "
              f"{cfg.tchr_model.vit.pretrained.split('code/')[1].split('/best_checkpoint')[0]}")
    else:
        print("Teacher VIT is not pretrained.")

    print("=" * 60)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('/home/projects/bagon/ilanaveh/code/Transformers/APViT/work_dirs', model_name)
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)

        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    print("=" * 60)
    print("GPUs (CUDA visible devices):", torch.cuda.device_count())
    print("Current device:", torch.cuda.current_device())
    print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
    local_rank_for_print = int(os.environ.get("LOCAL_RANK", 0))
    world_size_for_print = int(os.environ.get("WORLD_SIZE", 1))
    print(f"[PID {os.getpid()}] local_rank={local_rank_for_print} world_size={world_size_for_print} gpu={torch.cuda.current_device()}")
    print("=" * 60)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info

    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{pretty_text(cfg._cfg_dict.to_dict())}')

    # set random seeds
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, '
                    f'deterministic: {args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed

    tchr_model = build_classifier(cfg.tchr_model)
    tchr_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(tchr_model)
    tchr_model.eval()

    for p in tchr_model.parameters():
        p.requires_grad = False

    cfg.model['tchr_model'] = tchr_model

    model = build_classifier(cfg.model)
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    # remove tchr_model from cfg, to avoid later problems (e.g. when using pretty_text):
    tchr_model = cfg.model.pop('tchr_model')

    # for name, param in model.named_parameters():
    #     print(name)
    # exit()

    all_open = True
    if cfg.get('freeze_backbone', False):
        all_open = False
        for name, p in model.named_parameters():
            if not name.startswith("head.") and not name.startswith("vit.projs"):
                p.requires_grad = False
    elif cfg.get('freeze_cnn', False):
        all_open = False
        for name, p in model.named_parameters():
            if name.startswith("extractor."):
                p.requires_grad = False
    elif cfg.get('freeze_vit', False):
        all_open = False
        for name, p in model.named_parameters():
            if name.startswith("vit.") and not name.startswith("vit.projs"):
                p.requires_grad = False

    print("=" * 60)

    if all_open:
        print("Entire network open for training.")
    else:
        print("After freezing - current status:")
        for name, p in model.named_parameters():
            print(f'{name}: requires_grad = {p.requires_grad}')

    print("=" * 60)

    if cfg.get('freeze_extractor_batchnorm', False):
        model.extractor.register_forward_pre_hook(freeze_bn_statistics)
        print("CNN BatchNorm running statistics will remain fixed.")
        print("=" * 60)

    datasets = [build_dataset(cfg.data.train)]
    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        # val_dataset.pipeline = cfg.data.val.pipeline
        datasets.append(build_dataset(val_dataset))
    if cfg.checkpoint_config is not None:
        # save mmcls version, config file content and class names in
        # checkpoints as meta data
        cfg.checkpoint_config.meta = dict(
            mmcls_version=__version__,
            config=pretty_text(cfg._cfg_dict.to_dict()),
            CLASSES=datasets[0].CLASSES)
    # add an attribute for visualization convenience
    print(f'Train on {len(datasets[0])} samples')
    train_model(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    main()
