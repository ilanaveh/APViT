"""
29/10/26
Based on get_eval_results.py. But get the balanced accuracy, by averaging class-wise accuracies.
"""
import mmcv
import json
import numpy as np
import sys
import os
import gc
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tools import test

save2file = True
append2existing = True
file_name = 'results_balanced'
save_per_image_results = False
force_no_pooling_in_test = False
use_fixed_models = False  # Evaluate each RAF_blur{pt} model at every test blur.

# how many images from each class [Angry, Disgust, Fear, Sad, Happy, Surprise, Neutral]:
class_n = [162, 160, 74, 478, 1185, 329, 680]

# blurs = np.arange(17)
# blurs = [0, 1, 2, 4, 8, 16, 32, 64, 128]
# blurs = [0, 12, 16, 32, 64, 128]
blurs = [8]
# pt_blurs = ['0', '8', '0-8', '4', '0-4', '4-8', '2', '0-16']
# pt_blurs = ['0', '8', '0-8', '4-8', '2-8']
pt_blurs = ['0', '16', '0-16', '12', '0-12', '8', '0-16', '2-12', '2-16']
fr_suf = '_freeze'   # '_freeze' / ''
irse_suf = '_irse'   # '_irse' / ''
if use_fixed_models:
    model_names = [f'RAF_blur{pt_bl}{irse_suf}{fr_suf}' for pt_bl in pt_blurs]
else:
    model_names = [f'RAF_blur{bl}_pretrained{pt_bl}{irse_suf}{fr_suf}' for bl in blurs for pt_bl in pt_blurs]

model_names = [
    'RAF_blur8_mask_mouth_irse_freeze',
    'RAF_blur8_mask_mouth_patches_irse_freeze',
    'RAF_blur8_mask_eyes_irse_freeze',
    'RAF_blur8_mask_eyes_patches_irse_freeze',
    'RAF_blur8_mask_nose_irse_freeze',
    'RAF_blur8_mask_nose_patches_irse_freeze',
    'RAF_blur8_mask_forehead_irse_freeze',
    'RAF_blur8_mask_mouth_eyes_irse_freeze',
    'RAF_blur8_mask_mouth_pretrained0-8_irse_freeze',
    'RAF_blur8_mask_mouth_patches_pretrained0-8_irse_freeze',
    'RAF_blur8_mask_eyes_pretrained0-8_irse_freeze',
    'RAF_blur8_mask_eyes_patches_pretrained0-8_irse_freeze',
    'RAF_blur8_mask_forehead_pretrained0-8_irse_freeze',
    'RAF_blur8_mask_mouth_eyes_pretrained0-8_irse_freeze',
    'RAF_blur8_mask_nose_pretrained0-8_irse_freeze',
    'RAF_blur8_mask_nose_patches_pretrained0-8_irse_freeze',
]
suf = '_fix_projs'  # uncomment for 'RAF_blur8_pretrained0-8_freeze_fix_projs' model.
# suf = ''  # comment for 'RAF_blur8_pretrained0-8_freeze_fix_projs' model.

if 'RAF_blur8_pretrained0-8_freeze' in model_names:
    model_names[model_names.index('RAF_blur8_pretrained0-8_freeze')] += suf

if not use_fixed_models:
    for i, mdl in enumerate(model_names):
        if ('pretrained' in mdl) and (mdl.split('blur')[1].split('_')[0] == mdl.split('pretrained')[1].split('_')[0]):
            model_names[i] = mdl.split('_pretrained')[0] + irse_suf + fr_suf

test_blurs = {m: None for m in model_names}  # None for using original config.
for mdl in model_names:
    if use_fixed_models:
        test_blurs[mdl] = blurs
    else:
        test_blurs[mdl] = [int(mdl.split('blur')[1].split('_')[0])]

if append2existing and os.path.isfile(f"{file_name}.json"):
    with open(f"{file_name}.json", "r") as f:
        results = json.load(f)
    for mdl in model_names:
        if mdl not in results.keys():
            results[mdl] = {}
else:
    results = {m: {} for m in model_names}


def print_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        print(f"GPU allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU reserved:  {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

    import psutil
    process = psutil.Process(os.getpid())
    print(f"RAM used: {process.memory_info().rss / 1024**3:.2f} GB")


for mdl in model_names:
    cfg_pth = f'../configs/apvit/{mdl.replace(suf, "")}.py'
    cfg = mmcv.Config.fromfile(cfg_pth)

    print(mdl)
    for tb in test_blurs[mdl]:
        if f'test_{tb}_acc' in results[mdl]:
            continue

        if os.path.isfile(f'../work_dirs/{mdl}/epoch_40.pth'):
            test_args = [cfg_pth, f'../work_dirs/{mdl}/epoch_40.pth', '--return_labels']

            if use_fixed_models:
                test_args.extend(['--test_blur', str(tb)])
            else:
                if tb is not None:
                    test_args.extend(['--test_blur', str(tb)])
                else:
                    tb = cfg.data['test']['pipeline'][1]['sigma_min'] if cfg.data['test']['pipeline'][1]['type'] == \
                                                                         'GaussianBlur' else 0

            print(test_args)

            print("Before test:")
            print_memory()

            cur_results = test.main(test_args)

            print("After test:")
            print_memory()

            if save_per_image_results:
                save_dir = f'per_image_label_results/test_sigma_{tb}/{mdl}'
                os.makedirs(save_dir, exist_ok=True)

                with open(f'{save_dir}/per_image_results.json', 'w') as f:
                    json.dump(cur_results, f, indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else
                    x.item() if isinstance(x, np.generic) else str(x))

            assert [list(cur_results['target_label']).count(i) for i in range(7)] == class_n

            class_accs = np.array([np.sum([prd == tru for prd, tru in
                                           zip(cur_results['pred_label'], cur_results['target_label'])
                                           if tru == i]) / class_n[i] for i in range(7)])

            balanced_sem = np.sqrt(np.sum(class_accs * (1 - class_accs) / class_n)) / len(class_accs)

            mean_acc = class_accs.mean() * 100
            sem = balanced_sem * 100

            results[mdl][f'test_{tb}_acc'] = float(np.round(mean_acc, 2))
            results[mdl][f'test_{tb}_sem'] = float(np.round(sem, 2))

            if save2file:
                with open(f"{file_name}.json", "w") as f:
                    json.dump(results, f, indent=1)

            # Free memory before the next test run
            del cur_results
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print("After cleanup:")
            print_memory()

        else:
            print(f"Training of model {mdl} hasn't finished. Moving to next model...")

    del cfg
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

