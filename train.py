"""Train BEVNet on WaveTrack with its original recipe (D:/demo_org/train_bev.py).

BEVNet is a variant of MVDet designed to train and run on a laptop: stride-8 dilated ResNet-18 (ImageNet),
1x1 reduce 512 -> 128 channels, calibrated grid_sample projection of every view to a 5 cm BEV grid (ROI + 0.5 m),
view fusion by mean + max + number of seeing cameras (any camera count), BEV coordinate channels, a dilated
(1, 2, 4) convolutional head, and MVDet's per-view head/foot branch as auxiliary supervision.

Recipe: rectified Image_subsets resized to 960x544 (INTER_AREA, cached once), per-view colour jitter and random
scale/translation (applied to the view's sampling grid and head/foot points too), CenterNet focal loss on a
Gaussian BEV target (sigma 2 cells = 0.10 m), head/foot Gaussian MSE x1, AdamW lr 3e-4 (backbone x0.25,
weight decay 1e-4), OneCycle (10 % warm-up), batch 2 frames, 40 epochs, AMP, frozen backbone BatchNorm
statistics, seed 0. Evaluation: sigmoid heatmap, threshold 0.4, 5x5 NMS, 0.3 m minimum distance, 0.5 m match
radius, MODA/MODP. The weights are saved after the final epoch; test scores never select a checkpoint.

Settings:
    --train-ratio 0.8                  first 80 % of labelled frames train, last 20 % test (full labels)
    --train-ratio 0.8 --drop-ratio 60  same split, 60 % of the people of every TRAIN frame removed (seed 1)
    --train-ratio 1.0                  every labelled frame trains, no test (demo checkpoint)

    python train.py --dataset D:/DemoDataset/Dataset/WaveTrack --out runs/bevnet_full_e40.pt
"""
import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bevnet.frame_cache import CachedImages, IndexedImages, prefetch_batches, subset_cache  # noqa: E402
from bevnet.heatmap import decode, focal_loss  # noqa: E402
from bevnet.image import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from bevnet.labels import (bev_target, chronological_split, ground_points, load_people,  # noqa: E402
                           simulate_missing, view_annotations)
from bevnet.losses import head_foot_mse  # noqa: E402
from bevnet.metrics import moda_modp  # noqa: E402
from bevnet.model import BEVNet  # noqa: E402
from bevnet.projection import BevGrid, camera_grids  # noqa: E402
from bevnet.subset_data import ImageSubsetRecording  # noqa: E402

log = logging.getLogger('train_bevnet')
SIGMA_M = 0.10  # train_bev.py --sigma 2 (cells) x 5 cm


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, help='WaveTrack folder (calibrations/, Image_subsets/, annotations_positions/)')
    ap.add_argument('--out', required=True, help='checkpoint path; .log / .run.json / .split.json beside it')
    ap.add_argument('--train-ratio', type=float, default=0.8, help='chronological train fraction; 1.0 = no test')
    ap.add_argument('--test-frames', type=int, default=None,
                    help='last N labelled frames test, all earlier ones train; overrides --train-ratio')
    ap.add_argument('--drop-ratio', type=int, default=0, help='percent of people removed from every train frame')
    ap.add_argument('--drop-seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--bs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--img-w', type=int, default=960)
    ap.add_argument('--bev-cell', type=float, default=0.05)
    ap.add_argument('--sigma-m', type=float, default=SIGMA_M, help='BEV target Gaussian sigma in metres')
    ap.add_argument('--thresh', type=float, default=0.4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--aux-view', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--aux-weight', type=float, default=1.0)
    ap.add_argument('--eval-every', type=int, default=5, help='monitor test MODA every N epochs (0: final only)')
    ap.add_argument('--cache-dir', default=str(HERE / 'data' / 'cache'), help='resized image cache (~6.4 GB for WaveTrack): put it on a fast disk')
    ap.add_argument('--max-frames', type=int, default=None, help='smoke tests: use only the first N labelled frames')
    return ap.parse_args()


def gpu_batch(images_u8, device, train, grids, points=None):
    """uint8 BGR (B, N, h, w, 3) -> normalised (B, N, 3, h, w) + sampling grids; in train mode each view gets
    colour jitter and a random scale/translation, applied to its grid and its head/foot points as well."""
    B, N = images_u8.shape[:2]
    x = torch.from_numpy(images_u8).to(device).flip(-1).flatten(0, 1).permute(0, 3, 1, 2).float().div_(255.0)
    M = x.shape[0]
    p = torch.from_numpy(points).to(device) if points is not None else None
    g = grids[None].expand(B, -1, -1, -1, -1).flatten(0, 1).clone()
    if train:
        b = 1 + (torch.rand(M, 1, 1, 1, device=device) - 0.5) * 0.5
        c = 1 + (torch.rand(M, 1, 1, 1, device=device) - 0.5) * 0.5
        s = 1 + (torch.rand(M, 1, 1, 1, device=device) - 0.5) * 0.6
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        gray = x.mean(1, keepdim=True)
        x = ((x - mean) * c + mean) * b
        x = (gray + (x - gray) * s).clamp(0, 1)
        sc = 1 + (torch.rand(M, device=device) - 0.5) * 0.3
        t = (torch.rand(M, 2, device=device) - 0.5) * 0.2
        theta = torch.zeros(M, 2, 3, device=device)
        theta[:, 0, 0] = theta[:, 1, 1] = 1 / sc
        theta[:, :, 2] = -t / sc[:, None]
        aff = torch.nn.functional.affine_grid(theta, x.shape, align_corners=True)
        x = torch.nn.functional.grid_sample(x, aff, align_corners=True, padding_mode='zeros')
        invalid = (g.abs() > 1).any(-1, keepdim=True)
        g = g * sc.view(M, 1, 1, 1) + t.view(M, 1, 1, 2)
        g = torch.where(invalid, torch.full_like(g, -2.0), g)
        if p is not None:
            p = p.flatten(0, 1) * sc[:, None, None, None] + t[:, None, None, :]
            p = p.view(B, N, *p.shape[1:])
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    out = x.view(B, N, *x.shape[1:]), g.view(B, N, *g.shape[1:])
    return (*out, p) if points is not None else out


def in_grid(points, grid):
    return [p for p in points if grid.x0 <= p[0] < grid.x1 and grid.y0 <= p[1] < grid.y1]


class Split:
    """One side of the split: frames, cached images and (train) targets."""

    def __init__(self, frames, images, idx):
        self.frames = frames
        self.images = IndexedImages(images, [idx[f] for f in frames])
        self.tr_img = self.va_img = self.images  # prefetch_batches reads these names


def build_data(args, rec, size, grid, device):
    people = load_people(rec)
    frames = sorted(f for f in people if all(rec.image_path(k, f).is_file() for k in range(len(rec.cams))))
    if args.max_frames:
        frames = frames[:args.max_frames]
    if args.test_frames:
        if not 0 < args.test_frames < len(frames):
            raise ValueError(f'--test-frames {args.test_frames} needs 1..{len(frames) - 1} of {len(frames)} frames')
        train, test = frames[:-args.test_frames], frames[-args.test_frames:]
    else:
        train, test = chronological_split(frames, args.train_ratio)
    log.info(f'labelled frames {len(frames)} [{frames[0]}..{frames[-1]}] -> train {len(train)} '
             f'[{train[0]}..{train[-1]}], test {len(test)}' + (f' [{test[0]}..{test[-1]}]' if test else ''))
    # Missing annotations are simulated on train frames only; test labels stay complete.
    train_people, drop_stats = simulate_missing(people, train, args.drop_ratio / 100, args.drop_seed)
    log.info(f'train annotations: {drop_stats["total"] - drop_stats["hidden"]}/{drop_stats["total"]} people kept '
             f'(drop {args.drop_ratio}%, seed {args.drop_seed})')
    images = CachedImages(subset_cache(rec, frames, size, Path(args.cache_dir) / rec.name))
    idx = {f: i for i, f in enumerate(frames)}
    tr, te = Split(train, images, idx), (Split(test, images, idx) if test else None)
    sigma_cells = args.sigma_m / grid.cell
    tr.points = {f: in_grid(ground_points(train_people[f], rec.roi), grid) for f in train}
    tr.targets = torch.from_numpy(np.stack([bev_target(grid, tr.points[f], sigma_cells) for f in train])).float().to(device)
    tr.aux = view_annotations(rec, train_people, train, 'mvdet') if args.aux_view else None
    if te is not None:
        te.gts = [in_grid(ground_points(people[f], rec.roi), grid) for f in test]
    return tr, te, dict(train=train, test=test, drop_stats=drop_stats)


@torch.no_grad()
def predict(model, split, grids, device, batch=2):
    model.eval()
    heats = []
    batches = [(split, slice(i, i + batch)) for i in range(0, len(split.frames), batch)]
    for _, _, images in prefetch_batches(batches, validation=True):
        x, g = gpu_batch(images, device, False, grids)
        with torch.autocast('cuda', enabled=device.type == 'cuda'):
            heats.append(torch.sigmoid(model(x, g).float())[:, 0].cpu())
    model.train()
    return torch.cat(heats)


def evaluate(model, split, grids, grid, device, thresh):
    heats = predict(model, split, grids, device)
    return moda_modp([decode(h, grid, thresh) for h in heats], split.gts), heats


def fmt(m):
    return (f"MODA {m['MODA'] * 100:5.1f}  MODP {m['MODP'] * 100:5.1f}  P {m['precision'] * 100:5.1f}  "
            f"R {m['recall'] * 100:5.1f}  err {m['err_cm_mean']:5.1f} cm  TP/FP/FN {m['TP']}/{m['FP']}/{m['FN']}")


def setup_logging(path):
    formatter = logging.Formatter('%(asctime)s  %(message)s', '%m-%d %H:%M:%S')
    log.setLevel(logging.INFO)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, 'w', encoding='utf-8')):
        handler.setFormatter(formatter)
        log.addHandler(handler)


def main():
    args = parse_args()
    out = Path(args.out)
    setup_logging(out.with_suffix('.log'))
    log.info('train_bevnet ' + ' '.join(sys.argv[1:]))
    log.info('config: ' + ', '.join(f'{k}={v}' for k, v in vars(args).items()))
    if not 0 < args.train_ratio <= 1:
        raise ValueError('--train-ratio must be in (0, 1]')
    if not 0 <= args.drop_ratio < 100:
        raise ValueError('--drop-ratio must be in [0, 100)')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    rec = ImageSubsetRecording(args.dataset)
    W, H = rec.cams[0].image_size
    size = (args.img_w, int(round(args.img_w * H / W / 8)) * 8)
    grid = BevGrid.covering([rec.roi], cell=args.bev_cell)
    log.info(f'{rec} | input {size} | BEV grid {grid.shape} @ {grid.cell * 100:g} cm, X [{grid.x0:.2f}, {grid.x1:.2f}) '
             f'Y [{grid.y0:.2f}, {grid.y1:.2f}) | device {torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}')
    tr, te, split = build_data(args, rec, size, grid, device)
    out.with_suffix('.split.json').write_text(json.dumps(dict(
        method=(f'chronological, last {args.test_frames} labelled frames test, rest train' if args.test_frames else
                f'chronological first floor({args.train_ratio} * n) labelled frames train, rest test'),
        drop=dict(ratio=args.drop_ratio, seed=args.drop_seed, frames='train only', **split['drop_stats']),
        train=split['train'], test=split['test']), indent=1), encoding='utf-8')
    grids = camera_grids(rec.cams, grid).to(device)

    model = BEVNet('meanmax', None, grid.shape, 128, pretrained=True, aux_view=args.aux_view).to(device)
    model.train()
    head = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    opt = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': args.lr * 0.25},
                             {'params': head, 'lr': args.lr}], weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr.frames) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.25, args.lr], total_steps=steps,
                                                pct_start=max(0.1, 2 / steps))  # 0.1 for any real run
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda', init_scale=65536.0)
    aux_size = (H // 4, W // 4)  # MVDet head/foot maps at image / 4
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f'model BEVNet (meanmax, 128 ch) | {n_params / 1e6:.2f} M params')
    log.info(f'loss: BEV focal, target sigma {args.sigma_m:.3f} m | aux head/foot MSE '
             f'{"x" + str(args.aux_weight) if args.aux_view else "off"}')
    log.info(f'{args.epochs} epochs x {steps // args.epochs} batches of {args.bs}, AdamW lr {args.lr:g} '
             f'(backbone x0.25), OneCycle, AMP')

    history, t_start = [], time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        order = np.random.permutation(len(tr.frames))
        batches = [(tr, order[i:i + args.bs]) for i in range(0, len(order), args.bs)]
        sums = dict(loss=0., bev=0., aux=0.)
        for i, (_, b, images) in enumerate(prefetch_batches(batches), 1):
            opt.zero_grad(set_to_none=True)
            points = tr.aux[b] if args.aux_view else None
            prepared = gpu_batch(images, device, True, grids, points)
            x, g = prepared[:2]
            with torch.autocast('cuda', enabled=device.type == 'cuda'):
                output = model(x, g, return_aux=args.aux_view, aux_size=aux_size)
            logits, views = output if args.aux_view else (output, None)
            bev = focal_loss(logits[:, 0], tr.targets[b])
            aux = head_foot_mse(views, prepared[2]) if args.aux_view else logits.new_zeros(())
            loss = bev + args.aux_weight * aux
            if not torch.isfinite(loss):
                raise ValueError(f'non-finite loss in epoch {ep}, batch {i}')
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()
            for key, value in (('loss', loss), ('bev', bev), ('aux', aux)):
                sums[key] += value.item() * len(b)
            if i % 50 == 0:
                print(f'  ep {ep} batch {i}/{len(batches)} loss {sums["loss"] / (i * args.bs):.5f}', flush=True)
        n = len(tr.frames)
        dt = time.time() - t_ep
        eta = (time.time() - t_start) / ep * (args.epochs - ep)
        gpu = f'  vram {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB' if device.type == 'cuda' else ''
        row = dict(epoch=ep, lr=sched.get_last_lr()[1], seconds=dt, **{k: v / n for k, v in sums.items()})
        msg = (f'ep {ep:3d}/{args.epochs}  loss {row["loss"]:.5f} (bev {row["bev"]:.5f} aux {row["aux"]:.5f})  '
               f'lr {row["lr"]:.2e}  {dt:.0f}s  eta {eta / 60:.0f} min{gpu}')
        if te is not None and (ep == args.epochs or (args.eval_every and ep % args.eval_every == 0)):
            m, _ = evaluate(model, te, grids, grid, device, args.thresh)
            row['test'] = m
            msg += f'\n        test (monitor only) {fmt(m)}'
        log.info(msg)
        history.append(row)

    final = history[-1].get('test')
    sweep = {}
    if te is not None:
        heats = predict(model, te, grids, device)
        for thresh in (0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
            sweep[thresh] = moda_modp([decode(h, grid, thresh) for h in heats], te.gts)
        log.info(f'FINAL test @ {args.thresh}: {fmt(final)}')
        log.info('threshold sweep (information only): ' +
                 '  '.join(f'{t}: {m["MODA"] * 100:.1f}' for t, m in sweep.items()))
    # Same fields as the demo's BEVNet checkpoints, so realtime_demo loads the file directly.
    torch.save({'model': model.state_dict(), 'architecture': 'bevnet', 'model_config': {},
                'fusion': model.fusion, 'grid': vars(grid), 'img_size': size, 'thresh': args.thresh,
                'aux_view': args.aux_view, 'aux_kind': model.aux_kind, 'aux_weight': args.aux_weight,
                'epoch': args.epochs, 'metrics': final, 'cams': [c.name for c in rec.cams],
                'recordings': [f'{rec.name}/{rec.name}'], 'training_images': ['rectified_subset'],
                'split': dict(train_ratio=args.train_ratio, test_frames=args.test_frames,
                              train=len(split['train']), test=len(split['test'])),
                'config': vars(args)}, out)
    run = dict(architecture='bevnet', params_m=n_params / 1e6, sigma_m=args.sigma_m,
               gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None, img_size=size,
               grid=vars(grid), train_frames=len(split['train']), test_frames=len(split['test']),
               minutes=(time.time() - t_start) / 60, final_test=final,
               threshold_sweep={str(k): v for k, v in sweep.items()}, history=history, config=vars(args))
    out.with_suffix('.run.json').write_text(json.dumps(run, indent=1), encoding='utf-8')
    log.info(f'done in {run["minutes"]:.1f} min -> {out}')


if __name__ == '__main__':
    main()
