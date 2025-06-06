import time
import click
import torch
import numpy as np
import torch.optim.swa_utils as tsu
import torch.nn.functional as F

from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader

import cv2
import numpy as np


from aaa.utils import config as cfg
from aaa.utils import init_logging
from aaa.losses.threedim import dice_with_logits_loss, focal_with_logits_loss

from dataset import AMOSLIDCIDataset_, AMOSLIDCIMSDatasetAUG2_
from model import LineNet

import numpy as np

from itertools import product, chain
from joblib import Parallel, delayed
from torch.utils.data import Sampler

def voxel_random_selector(voxel_shape, case_keys, shapes, n_count=1):
    assert type(case_keys) in {list, tuple}
    assert len(case_keys) == len(shapes)

    n_cases = np.arange(len(case_keys))

    for _ in np.arange(n_count):
        case_idx = np.random.choice(n_cases)

        case_key = case_keys[case_idx]
        case_shape = shapes[case_idx]

        selector = ()

        for voxel_size, case_size in zip(voxel_shape, case_shape):
            if voxel_size is None:
                selector = (*selector, slice(0, None))
            else:
                assert voxel_size <= case_size

                if voxel_size == case_size:
                    coord = 0
                else:
                    coord = np.random.choice(case_size - (voxel_size - 1))

                selector = (*selector, slice(coord, coord + voxel_size))

        yield case_key, selector

class VoxelRandomSampler(Sampler):
    def __init__(self, voxel_shape, case_keys, shapes, n_count=1):
        self.voxel_shape = voxel_shape
        self.case_keys = case_keys
        self.shapes = shapes
        self.n_count = n_count

    def __iter__(self):
        yield from voxel_random_selector( self.voxel_shape,
                                          self.case_keys,
                                          self.shapes,
                                          self.n_count )

    def __len__(self):
        return self.n_count

def voxel_sequential_selector(voxel_shape, case_keys, shapes, steps):
    assert type(case_keys) in {list, tuple}
    assert len(voxel_shape) == len(steps)

    for idx, case_key in enumerate(case_keys):
        ranges = ()

        for step, voxel_size, case_size in zip(steps, voxel_shape, shapes[idx]):
            assert case_size >= voxel_size

            range_ = chain(np.arange(0, case_size - voxel_size, step), (case_size - voxel_size ,))
            ranges = (*ranges, range_)

        for point in product(*ranges):
            selector = ()

            for coord, voxel_size in zip(point, voxel_shape):
                selector = (*selector, slice(coord, coord+voxel_size))

            yield case_key, selector

class VoxelSequentialSampler(Sampler):
    def __init__(self, voxel_shape, case_keys, shapes, steps):
        self.voxel_shape = voxel_shape
        self.case_keys = case_keys
        self.shapes = shapes
        self.steps = steps

    def __iter__(self):
        yield from voxel_sequential_selector( self.voxel_shape,
                                              self.case_keys,
                                              self.shapes,
                                              self.steps )

    def __len__(self):
        return len([*voxel_sequential_selector( self.voxel_shape,
                                                self.case_keys,
                                                self.shapes,
                                                self.steps )])

def __voxel_batch_generator_without_parallelization(imgs, masks, selections):
    voxels_batch = list()
    masks_batch = list()

    for case_key, selector in selections:
        voxels_batch.append(imgs[case_key][selector])
        masks_batch.append(masks[case_key][selector])

    return np.array(voxels_batch), np.array(masks_batch)

def __select(array, case_key, selector):
    return array[case_key][selector]

def __voxel_batch_generator_with_parallelization(imgs, masks, selections, *, njobs):
    voxels_batch = Parallel(n_jobs=njobs)(delayed(__select)(imgs, case_key, selector) for case_key, selector in selections)
    masks_batch = Parallel(n_jobs=njobs)(delayed(__select)(masks, case_key, selector) for case_key, selector in selections)

    return np.array(voxels_batch), np.array(masks_batch)

def voxel_batch_generator(imgs, masks, selections, *, njobs=1):
    if njobs == 1:
        return __voxel_batch_generator_without_parallelization(imgs, masks, selections)
    else:
        return __voxel_batch_generator_with_parallelization(imgs, masks, selections, njobs=njobs)

    return np.array(voxels_batch), np.array(masks_batch)

def __respace_iterate_zero_axis(data, fx, fy, interpolation):
    rdata = list()

    for idx in np.arange(data.shape[0]):
        rdatum = cv2.resize( data[idx],
                             None,
                             fx=fx,
                             fy=fy,
                             interpolation=interpolation )

        rdata.append(rdatum)

    return np.array(rdata)

def __respace_iterate_second_axis(data, fx, fy, interpolation):
    rdata = list()

    for idx in np.arange(data.shape[2]):
        rdatum = cv2.resize( data[:,:,idx],
                             None,
                             fx=fx,
                             fy=fy,
                             interpolation=interpolation )

        rdata.append(rdatum)

    rdata = np.array(rdata)
    rdata = rdata.transpose(1, 2, 0)

    return rdata

def respace(data, spacing, nspacing, interpolation=cv2.INTER_NEAREST):
    xspacing, yspacing, zspacing = spacing
    xnspacing, ynspacing, znspacing = nspacing

    xzoom, yzoom, zzoom = xspacing / xnspacing, yspacing / ynspacing, zspacing / znspacing

    data = __respace_iterate_second_axis( data,
                                          yzoom,
                                          xzoom,
                                          interpolation )

    data = __respace_iterate_zero_axis( data,
                                        zzoom,
                                        1.,
                                        interpolation )

    return data

def reshape(data, shape, nshape, interpolation=cv2.INTER_NEAREST):
    xsize, ysize, zsize = shape
    xnsize, ynsize, znsize = nshape

    xzoom, yzoom, zzoom = xnsize / xsize, ynsize / ysize, znsize / zsize

    data = __respace_iterate_second_axis( data,
                                          yzoom,
                                          xzoom,
                                          interpolation )

    data = __respace_iterate_zero_axis( data,
                                        zzoom,
                                        1.,
                                        interpolation )

    return data

config = dict()

def init_global_config(**kwargs):
    cfg.init_timestamp(config)
    cfg.init_run_command(config)
    cfg.init_kwargs(config, kwargs)
    init_logging(config, __name__, config['LOGGER_TYPE'], filename=config['PREFIX']+'logger_name.txt')
    cfg.init_device(config)
    cfg.init_verboser(config, logger=config['LOGGER'])
    cfg.init_options(config)

def load_data():
    datapath = Path('../cdata')

    dataset = AMOSLIDCIMSDatasetAUG2_(
        datapath,
        config['SPLIT_OPTIONS']['train'],
        channels=config['LOADER_OPTIONS']['channels'],
        shape=config['SHAPE'],
    )

    dataset_val = AMOSLIDCIDataset_(
        datapath,
        config['SPLIT_OPTIONS']['val'],
        channels=config['LOADER_OPTIONS']['channels'],
        shape=config['SHAPE']
    )

    dataset_test = AMOSLIDCIDataset_(
        datapath,
        config['SPLIT_OPTIONS']['test'],
        channels=config['LOADER_OPTIONS']['channels'],
        shape=config['SHAPE']
    )

    return { 'train': dataset, 'val': dataset_val, 'test': dataset_test }

def collate_fn(batch):
    voxels, masks, pointses, keys, selectors = zip(*batch)

    selections = [*zip(keys, selectors)]

    shapes = np.stack([ voxel.shape[1:] for voxel in voxels ])
    mshape = np.max(shapes, axis=0)

    msize = np.max([points.shape[0] for points in pointses])

    pvoxels = []
    pmasks = []
    ppointses = []
    lpointses = []

    for voxel, mask, points in zip(voxels, masks, pointses):
        voxel = torch.tensor(voxel, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.long)

        shape = np.array(voxel.shape[1:])
        pads = mshape - shape

        lxpad = pads[0] // 2
        rxpad = pads[0] - lxpad

        lypad = pads[1] // 2
        rypad = pads[1] - lypad

        lzpad = pads[2] // 2
        rzpad = pads[2] - lzpad

        pvoxel = torch.nn.functional.pad(voxel, (lzpad, rzpad, lypad, rypad, lxpad, rxpad), mode='constant', value=0)
        pmask = torch.nn.functional.pad(mask, (lzpad, rzpad, lypad, rypad, lxpad, rxpad), mode='constant', value=0)

        pvoxels.append(pvoxel)
        pmasks.append(pmask)

        points = 2 * ((points + np.array([lxpad, lypad, lzpad])) / ( mshape - 1) - 0.5)
        lpointses.append(points.shape[0])

        points = torch.tensor(points, dtype=torch.float32)
        ppoints = torch.nn.functional.pad(points, (0, 0, 0, msize - points.shape[0]), mode='constant', value=0)
        ppointses.append(ppoints)

    pvoxels = torch.stack(pvoxels)
    pmasks = torch.stack(pmasks)

    lpointses = np.array(lpointses, dtype=np.int16)
    lpointses = torch.tensor(lpointses, dtype=torch.long)
    pointses = torch.stack(ppointses)

    return pvoxels, pmasks, pointses, lpointses, selections

def collate_fn_eval(batch):
    voxels, masks, pointses, keys, selectors = zip(*batch)

    shapes = np.stack([ voxel.shape[1:] for voxel in voxels ])
    mshape = np.max(shapes, axis=0)

    pvoxels = []

    for voxel in voxels:
        voxel = torch.tensor(voxel, dtype=torch.float32)

        shape = np.array(voxel.shape[1:])
        pads = mshape - shape

        lxpad = pads[0] // 2
        rxpad = pads[0] - lxpad

        lypad = pads[1] // 2
        rypad = pads[1] - lypad

        lzpad = pads[2] // 2
        rzpad = pads[2] - lzpad

        pvoxel = torch.nn.functional.pad(voxel, (lzpad, rzpad, lypad, rypad, lxpad, rxpad), mode='constant', value=0)

        pvoxels.append(pvoxel)

    pvoxels = torch.stack(pvoxels)

    return pvoxels

from pytorch3d.loss import chamfer_distance, mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency

def point_edge_loss(vertices, edges):
    vedges = torch.diff(vertices[:, edges], dim=1).squeeze(1)
    edgelen = torch.linalg.norm(vedges, dim=2)

    with torch.no_grad():
        target_length = edgelen.mean(1)[:, None]

    return ((edgelen - target_length).pow(2) + edgelen.pow(2)).mean()

def inner_supervised(model, voxels_batch, masks_batch, points_batch, lpointses_batch):
    voxels_batch = voxels_batch.to(config['DEVICE'])
    masks_batch = masks_batch.to(config['DEVICE'])

    masks, pointses, edges = model(voxels_batch)

    cross_entropy_loss = focal_with_logits_loss(masks_batch, masks, average='macro', activation='softmax') + \
                         dice_with_logits_loss(masks_batch, masks, average='macro', activation='softmax')

    cross_entropy_loss = cross_entropy_loss

    chamfer_loss = torch.tensor(0, dtype=torch.float32, device=config['DEVICE'])
    edge_loss = torch.tensor(0, dtype=torch.float32, device=config['DEVICE'])
    direction_consistency_loss = torch.tensor(0, dtype=torch.float32, device=config['DEVICE'])
    displacement_loss = torch.tensor(0, dtype=torch.float32, device=config['DEVICE'])

    mesh_l0_loss = torch.tensor(0, dtype=torch.float, device=config['DEVICE'])
    mesh_l1_loss = torch.tensor(0, dtype=torch.float, device=config['DEVICE'])
    mesh_l2_loss = torch.tensor(0, dtype=torch.float, device=config['DEVICE'])
    mesh_l3_loss = torch.tensor(0, dtype=torch.float, device=config['DEVICE'])
    mesh_l4_loss = torch.tensor(0, dtype=torch.float, device=config['DEVICE'])

    if config['REPR']:
        coef = ( masks_batch.shape[1]**2 + masks_batch.shape[2]**2 + masks_batch.shape[3]**2 ) **0.5
    else:
        coef = 1

    for (mesh_loss, points) in zip([mesh_l0_loss, mesh_l1_loss, mesh_l2_loss, mesh_l3_loss, mesh_l4_loss], pointses):
        vertices = points.float()

        ext_vertices = vertices[:, :, None, None]
        ext_feats = F.grid_sample(masks.detach(), torch.flip(ext_vertices, (4, )), mode='bilinear', padding_mode='border', align_corners=False)

        loss_ = focal_with_logits_loss(torch.ones_like(ext_feats)[:, 0].long(), ext_feats, average='macro', activation='softmax') + \
        dice_with_logits_loss(torch.ones_like(ext_feats)[:, 0].long(), ext_feats, average='macro', activation='softmax')

        target_vertices = points_batch.float().cuda()
        lpointses_batch = lpointses_batch.cuda()

        cd1, _ = chamfer_distance(vertices, target_vertices, y_lengths=lpointses_batch)
        chamfer_loss += config['LC1'] * cd1 * coef
        mesh_loss += config['LC1'] * cd1 * coef

        edge_loss += config['LC4'] * 0.5 * point_edge_loss(vertices, edges) * coef
        mesh_loss += config['LC4'] * 0.5 * point_edge_loss(vertices, edges) * coef

        direction_consistency_loss += config['LC5'] * loss_
        mesh_loss += config['LC5'] * loss_ 

    voxel_loss = config['LC2'] * cross_entropy_loss

    loss = voxel_loss + mesh_l0_loss + mesh_l1_loss + mesh_l2_loss + mesh_l3_loss + mesh_l4_loss

    assert torch.isfinite(loss)

    return ( loss,
             voxel_loss,
             mesh_l0_loss,
             mesh_l1_loss,
             mesh_l2_loss,
             mesh_l3_loss,
             mesh_l4_loss,
             chamfer_loss / 5,
             cross_entropy_loss,
             edge_loss / 5,
             direction_consistency_loss / 5,
             displacement_loss / 5 )

def inner_train_loop(averaged_model, model, avgs, opt, shed, dataset):
    model.train()

    batch_losses = list()

    batch_chamfer_losses = list()
    batch_cross_entropy_losses = list()
    batch_edge_losses = list()
    batch_direction_consistency_losses = list()
    batch_displacement_losses = list()

    datasampler = VoxelRandomSampler( (1, 1, config['SHAPE'][2]),
                                      dataset.keys,
                                      dataset.shapes,
                                      config['N_ITERATIONS'] * config['BATCH_SIZE'] * config['ACCUMULATION_STEPS'] )

    dataloader = DataLoader( dataset,
                             batch_size=config['BATCH_SIZE'],
                             sampler=datasampler,
                             collate_fn=collate_fn,
                             num_workers=3,
                             pin_memory=False,
                             prefetch_factor=3 )

    avg_voxel_loss, avg_mesh_l0_loss, avg_mesh_l1_loss, avg_mesh_l2_loss, avg_mesh_l3_loss, avg_mesh_l4_loss = avgs
    alpha = config['ALPHA']

    for step_idx, (voxels_batch, masks_batch, points_batch, lpointses_batch, _) in config['VERBOSER'](enumerate(dataloader), total=len(dataloader)):
        loss, voxel_loss, mesh_l0_loss, mesh_l1_loss, mesh_l2_loss, mesh_l3_loss, mesh_l4_loss, chamfer_loss, cross_entropy_loss, edge_loss, direction_consistency_loss, displacement_loss = inner_supervised(model, voxels_batch, masks_batch, points_batch, lpointses_batch)

        avg_voxel_loss = alpha * avg_voxel_loss + (1 - alpha) * voxel_loss.item()
        avg_mesh_l0_loss = alpha * avg_mesh_l0_loss + (1 - alpha) * mesh_l0_loss.item()
        avg_mesh_l1_loss = alpha * avg_mesh_l1_loss + (1 - alpha) * mesh_l1_loss.item()
        avg_mesh_l2_loss = alpha * avg_mesh_l2_loss + (1 - alpha) * mesh_l2_loss.item()
        avg_mesh_l3_loss = alpha * avg_mesh_l3_loss + (1 - alpha) * mesh_l3_loss.item()
        avg_mesh_l4_loss = alpha * avg_mesh_l4_loss + (1 - alpha) * mesh_l4_loss.item()

        norm_voxel_loss = voxel_loss / avg_voxel_loss
        norm_mesh_l0_loss = mesh_l0_loss / avg_mesh_l0_loss
        norm_mesh_l1_loss = mesh_l1_loss / avg_mesh_l1_loss
        norm_mesh_l2_loss = mesh_l2_loss / avg_mesh_l2_loss
        norm_mesh_l3_loss = mesh_l3_loss / avg_mesh_l3_loss
        norm_mesh_l4_loss = mesh_l4_loss / avg_mesh_l4_loss

        loss = norm_voxel_loss + norm_mesh_l0_loss + norm_mesh_l1_loss + norm_mesh_l2_loss + norm_mesh_l3_loss + norm_mesh_l4_loss

        loss.backward()

        if (step_idx + 1) % config['ACCUMULATION_STEPS'] == 0:
            opt.step()
            #shed.step()
            opt.zero_grad(set_to_none=True)

        batch_losses.append(loss.item())

        batch_chamfer_losses.append(chamfer_loss.item())
        batch_cross_entropy_losses.append(cross_entropy_loss.item())
        batch_edge_losses.append(edge_loss.item())
        batch_direction_consistency_losses.append(direction_consistency_loss.item())
        batch_displacement_losses.append(displacement_loss.item())

        averaged_model.update_parameters(model)

    datasampler = VoxelRandomSampler( (1, 1, config['SHAPE'][2]),
                                      dataset.keys,
                                      dataset.shapes,
                                      config['N_ITERATIONS'] * config['BATCH_SIZE'] // 4 )

    dataloader = DataLoader( dataset,
                             batch_size=config['BATCH_SIZE'],
                             sampler=datasampler,
                             collate_fn=collate_fn_eval,
                             num_workers=2,
                             pin_memory=False,
                             prefetch_factor=2 )

    tsu.update_bn(dataloader, averaged_model, device=config['DEVICE'])

    return ( np.mean(batch_losses),
             np.mean(batch_chamfer_losses),
             np.mean(batch_cross_entropy_losses),
             np.mean(batch_edge_losses), 
             np.mean(batch_direction_consistency_losses),
             np.mean(batch_displacement_losses), )

def get_ema_avg_fn(decay=0.99):
    @torch.no_grad()
    def ema_update(ema_param, current_param, num_averaged):
        return decay * ema_param + (1 - decay) * current_param

    return ema_update

def fit(model, data):
    averaged_model = tsu.AveragedModel(model, avg_fn=get_ema_avg_fn())

    model.to(config['DEVICE'])
    averaged_model.to(config['DEVICE'])

    avg_voxel_loss = 1.0
    avg_mesh_l0_loss = 1.0
    avg_mesh_l1_loss = 1.0
    avg_mesh_l2_loss = 1.0
    avg_mesh_l3_loss = 1.0
    avg_mesh_l4_loss = 1.0

    avgs = avg_voxel_loss, avg_mesh_l0_loss, avg_mesh_l1_loss, avg_mesh_l2_loss, avg_mesh_l3_loss, avg_mesh_l4_loss

    opt = torch.optim.AdamW(model.parameters(), lr=config['LEARNING_RATE'], eps=1e-3)
    shed = None

    for epoch in range(config['EPOCHS']):
        start_time = time.perf_counter()

        loss, chamfer_loss, cross_entropy_loss, edge_loss, normal_consistency_loss, displacement_loss = inner_train_loop( averaged_model, model, avgs,
                                 opt,
                                 shed,
                                 data['train'] )

        score, additional = inner_val_loop( averaged_model,
                                            data['test'] )

        store(averaged_model.module)

def load(model, name):
    state = torch.load(name, map_location=config['DEVICE'])

    model.load_state_dict(state)

def store(model):
    state = model.state_dict()
    path = config['MODELNAME']

    torch.save(state, path)

@click.command()
@click.option('--alpha', '-alpha', type=float, default=0.9)
@click.option('--split_options_path', '-sop', type=str, default='split_options.yaml')
@click.option('--repr', is_flag=True)
@click.option('--nneighbours', '-nns', type=int, default=8)
@click.option('--npoints', '-npoints', type=int, default=96)
@click.option('--lc1', '-lc1', type=float, default=1)
@click.option('--lc2', '-lc2', type=float, default=1)
@click.option('--lc3', '-lc3', type=float, default=0.1)
@click.option('--lc4', '-lc4', type=float, default=1)
@click.option('--lc5', '-lc5', type=float, default=0.1)
@click.option('--lc6', '-lc6', type=float, default=0.)
@click.option('--modelname', '-mn', type=str, default='model_linenet.pth')
@click.option('--loader_options_path', '-lop', type=str, default='loader_options.yaml')
@click.option('--learning_rate', '-lr', type=float, default=1e-3)
@click.option('--max_learning_rate', '-mlr', type=float, default=1e-3)
@click.option('--batch_size', '-bs', type=int, default=1)
@click.option('--accumulation_steps', '-as', type=int, default=1, help='The number of iteration to accumulate gradients')
@click.option('--epochs', '-e', type=int, default=30, help='The number of epoch per train loop')
@click.option('--stop_epochs', '-se', type=int, default=5)
@click.option('--n_iterations', '-ni', type=int, default=500, help='The number of iteration per epoch')
@click.option('--logger_type', '-lt', type=click.Choice(['stream', 'file'], case_sensitive=False), default='stream')
@click.option('--verbose', is_flag=True, help='Whether progress bars are showed')

def main(**kwargs):
    init_global_config(**kwargs)

    config['SHAPE'] = (1, 1, 1)

    print(f'load data')
    data = load_data()

    model = LineNet( in_channels=1, out_channels=2, npoints=96 )
    
    print(f'fit model')
    fit(model, data)

    print(f'store model')
    store(model)

if __name__ == '__main__':
    main()
