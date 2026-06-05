"""
    GAEFeat training script.
"""

import argparse
import os
import time
import sys
sys.path.append(os.path.dirname(__file__))

def parse_arguments():
    parser = argparse.ArgumentParser(description="GAEFeat training script.")
    parser.add_argument('--name',type=str,default='GAEFeat',help='set process name')
    
    # MegaDepth dataset setting
    parser.add_argument('--use_megadepth',action='store_true')
    parser.add_argument('--megadepth_root_path', type=str,
                        default='./data/MegaDepth',
                        help='Path to the MegaDepth dataset root directory.')
    parser.add_argument('--megadepth_batch_size', type=int, default=6)
    
    # COCO20k dataset setting
    parser.add_argument('--use_coco',action='store_true')
    parser.add_argument('--coco_root_path', type=str, default='./data/coco_20k',
                        help='Path to the COCO20k dataset root directory.')
    parser.add_argument('--coco_batch_size',type=int,default=4)
    
    parser.add_argument('--ckpt_save_path', type=str, default='./trained_weights/gaefeat',
                        help='Path to save the checkpoints.')
    parser.add_argument('--init_weight', type=str, default='',
                        help='Optional checkpoint used to initialize GAEFeat. Empty string disables loading.')
    parser.add_argument('--n_steps', type=int, default=160_000,
                        help='Number of training steps. Default is 160000.')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate. Default is 0.0003.')
    parser.add_argument('--lr_backbone', type=float, default=None,
                        help='Optional learning rate for the convolutional backbone.')
    parser.add_argument('--lr_heads', type=float, default=None,
                        help='Optional learning rate for descriptor/keypoint/normal/fine heads.')
    parser.add_argument('--lr_geometry', type=float, default=None,
                        help='Optional learning rate for GeometryEnhancement.')
    parser.add_argument('--lr_feature_boost', type=float, default=None,
                        help='Optional learning rate for FeatureBooster.')
    parser.add_argument('--gamma_steplr', type=float, default=0.5,
                        help='Gamma value for StepLR scheduler. Default is 0.5.')
    parser.add_argument('--training_res', type=lambda s: tuple(map(int, s.split(','))),
                        default=(800, 608), help='Training resolution as width,height. Default is (800, 608).')
    parser.add_argument('--device_num', type=str, default='0',
                        help='Device number to use for training. Default is "0".')
    parser.add_argument('--dry_run', action='store_true',
                        help='If set, perform a dry run training with a mini-batch for sanity check.')
    parser.add_argument('--save_ckpt_every', type=int, default=500,
                        help='Save checkpoints every N steps. Default is 500.')
    parser.add_argument('--use_coord_loss',action='store_true',help='Enable coordinate loss')
    parser.add_argument('--lambda_desc', type=float, default=1.0,
                        help='Weight for descriptor loss before FeatureBooster.')
    parser.add_argument('--lambda_boost_desc', type=float, default=0.0,
                        help='Weight for descriptor loss after FeatureBooster.')
    parser.add_argument('--lambda_keypoint', type=float, default=1.0,
                        help='Weight for keypoint loss.')
    parser.add_argument('--lambda_normal', type=float, default=1.0,
                        help='Weight for normal loss.')
    parser.add_argument('--lambda_coord', type=float, default=1.0,
                        help='Weight for coordinate loss when --use_coord_loss is enabled.')
    parser.add_argument('--lambda_geometry_consistency', type=float, default=0.0,
                        help='Weight for consistency between base descriptor D and enhanced descriptor D_hat.')
    parser.add_argument('--freeze_backbone', action='store_true',
                        help='Freeze convolutional backbone and train only heads / geometry / booster.')
    parser.add_argument('--freeze_feature_booster', action='store_true',
                        help='Freeze FeatureBooster during warmup.')
    parser.add_argument('--freeze_geometry', action='store_true',
                        help='Freeze GeometryEnhancement for ablations.')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of workers for MegaDepth dataloader.')

    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device_num
    if args.dry_run:
        args.n_steps = 1
        args.save_ckpt_every = 1

    return args

args = parse_arguments()

import torch
from torch import nn
from torch import optim
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Dataset, DataLoader

import numpy as np
import tqdm
import glob

from models.gaefeat_model import GAEFeatModel
from loss.loss import GAEFeatLoss
from utils.config import featureboost_config
from models.interpolator import InterpolateSparse2d
from utils.depth_anything_wrapper import DepthAnythingExtractor
from utils.alike_wrapper import ALikeExtractor

from dataset import megadepth_wrapper
from dataset import coco_wrapper
from dataset.megadepth import MegaDepthDataset
from dataset.coco_augmentor import COCOAugmentor

import setproctitle


BACKBONE_PREFIXES = (
    'conv1a', 'conv1b', 'conv2a', 'conv2b', 'conv3a', 'conv3b',
    'conv4a', 'conv4b', 'conv5a', 'conv5b',
    'upsample4', 'upsample5', 'conv_fusion45', 'conv_fusion34',
)
HEAD_PREFIXES = ('keypoint_head', 'descriptor_head', 'depth_head', 'fine_matcher')


def set_freezing(model, freeze_backbone=False, freeze_feature_booster=False, freeze_geometry=False):
    for name, parameter in model.named_parameters():
        if freeze_backbone and name.startswith(BACKBONE_PREFIXES):
            parameter.requires_grad = False
        if freeze_feature_booster and name.startswith('feature_boost'):
            parameter.requires_grad = False
        if freeze_geometry and name.startswith('geometry_enhance'):
            parameter.requires_grad = False


def parameter_group_for(model, prefixes, lr):
    params = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith(prefixes)
    ]
    return {'params': params, 'lr': lr} if params else None


def build_optimizer(model, base_lr, lr_backbone=None, lr_heads=None, lr_geometry=None, lr_feature_boost=None):
    if all(value is None for value in (lr_backbone, lr_heads, lr_geometry, lr_feature_boost)):
        return optim.Adam(filter(lambda x: x.requires_grad, model.parameters()), lr=base_lr)

    groups = []
    assigned = set()
    prefix_specs = [
        (BACKBONE_PREFIXES, lr_backbone if lr_backbone is not None else base_lr),
        (HEAD_PREFIXES, lr_heads if lr_heads is not None else base_lr),
        (('geometry_enhance',), lr_geometry if lr_geometry is not None else base_lr),
        (('feature_boost',), lr_feature_boost if lr_feature_boost is not None else base_lr),
    ]
    for prefixes, lr in prefix_specs:
        group = parameter_group_for(model, prefixes, lr)
        if group is not None:
            groups.append(group)
            assigned.update(id(parameter) for parameter in group['params'])

    remaining = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in assigned
    ]
    if remaining:
        groups.append({'params': remaining, 'lr': base_lr})
    return optim.Adam(groups, lr=base_lr)


def geometry_consistency_loss(*geometry_aux_items):
    losses = []
    for aux in geometry_aux_items:
        base = F.normalize(aux['base_descriptor'], p=2, dim=1, eps=1e-6)
        enhanced = F.normalize(aux['enhanced_descriptor'], p=2, dim=1, eps=1e-6)
        cosine = (base * enhanced).sum(dim=1).clamp(-1.0, 1.0)
        losses.append((1.0 - cosine).mean())
    if not losses:
        raise ValueError('geometry_consistency_loss expects at least one geometry aux item')
    return torch.stack(losses).mean()


class Trainer():
    def __init__(self, megadepth_root_path,use_megadepth,megadepth_batch_size,
                       coco_root_path,use_coco,coco_batch_size,
                       ckpt_save_path, 
                       model_name = 'GAEFeat',
                       n_steps = 160_000, lr= 3e-4, gamma_steplr=0.5, 
                       training_res = (800, 608), device_num="0", dry_run = False,
                       save_ckpt_every = 500, use_coord_loss = False, init_weight = '',
                       lr_backbone = None, lr_heads = None, lr_geometry = None, lr_feature_boost = None,
                       lambda_desc = 1.0, lambda_boost_desc = 0.0, lambda_keypoint = 1.0,
                       lambda_normal = 1.0, lambda_coord = 1.0,
                       lambda_geometry_consistency = 0.0,
                       freeze_backbone = False, freeze_feature_booster = False, freeze_geometry = False,
                       num_workers = 8):
        print(f'MegeDepth: {use_megadepth}-{megadepth_batch_size}')
        print(f'COCO20k: {use_coco}-{coco_batch_size}')
        print(f'Coordinate loss: {use_coord_loss}')
        print(f'Freeze backbone: {freeze_backbone}')
        print(f'Freeze FeatureBooster: {freeze_feature_booster}')
        print(f'Freeze GeometryEnhancement: {freeze_geometry}')
        print(f'Loss weights: desc={lambda_desc} boost_desc={lambda_boost_desc} '
              f'keypoint={lambda_keypoint} normal={lambda_normal} coord={lambda_coord}')
        print(f'Geometry consistency lambda: {lambda_geometry_consistency}')
        self.dev = torch.device ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # training model
        self.net = GAEFeatModel(featureboost_config, use_kenc=False, use_normal=True, use_cross=True).to(self.dev)
        if init_weight:
            if os.path.exists(init_weight):
                state_dict = torch.load(init_weight, map_location='cpu')
                missing, unexpected = self.net.load_state_dict(state_dict, strict=False)
                print(f'Initialized GAEFeat from {init_weight}')
                print(f'Missing keys: {len(missing)} Unexpected keys: {len(unexpected)}')
            else:
                print(f'Init weight not found, training from scratch: {init_weight}')
        self.loss_fn=GAEFeatLoss(self.dev,lam_descs=1,lam_kpts=2,lam_heatmap=1)
        set_freezing(
            self.net,
            freeze_backbone=freeze_backbone,
            freeze_feature_booster=freeze_feature_booster,
            freeze_geometry=freeze_geometry,
        )
        trainable = sum(parameter.numel() for parameter in self.net.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in self.net.parameters())
        print(f'Trainable parameters: {trainable}/{total}')
        
        # depth-anything model
        self.depth_net=DepthAnythingExtractor('vits',self.dev,256)
        
        # alike model
        self.alike_net=ALikeExtractor('alike-t',self.dev)

        #Setup optimizer 
        self.steps = n_steps
        self.opt = build_optimizer(
            self.net,
            lr,
            lr_backbone=lr_backbone,
            lr_heads=lr_heads,
            lr_geometry=lr_geometry,
            lr_feature_boost=lr_feature_boost,
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=10_000, gamma=gamma_steplr)

        ##################### COCO INIT ##########################
        self.use_coco=use_coco
        self.coco_batch_size=coco_batch_size
        if self.use_coco:
            self.augmentor=COCOAugmentor(
                img_dir=coco_root_path,
                device=self.dev,load_dataset=True,
                batch_size=self.coco_batch_size,
                out_resolution=training_res,
                warp_resolution=training_res,
                sides_crop=0.1,
                max_num_imgs=3000,
                num_test_imgs=5,
                photometric=True,
                geometric=True,
                reload_step=4000
            )
        ##################### COCO END #######################


        ##################### MEGADEPTH INIT ##########################
        self.use_megadepth=use_megadepth
        self.megadepth_batch_size=megadepth_batch_size
        if self.use_megadepth:
            TRAIN_BASE_PATH = f"{megadepth_root_path}/train_data/megadepth_indices"
            TRAINVAL_DATA_SOURCE = f"{megadepth_root_path}/MegaDepth_v1"

            TRAIN_NPZ_ROOT = f"{TRAIN_BASE_PATH}/scene_info_0.1_0.7"

            npz_paths = glob.glob(TRAIN_NPZ_ROOT + '/*.npz')[:]
            megadepth_dataset = torch.utils.data.ConcatDataset( [MegaDepthDataset(root_dir = TRAINVAL_DATA_SOURCE,
                            npz_path = path) for path in tqdm.tqdm(npz_paths, desc="[MegaDepth] Loading metadata")] )

            self.megadepth_dataloader = DataLoader(
                megadepth_dataset,
                batch_size=megadepth_batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=num_workers > 0,
            )
            self.megadepth_data_iter = iter(self.megadepth_dataloader)
        ##################### MEGADEPTH INIT END #######################

        os.makedirs(ckpt_save_path, exist_ok=True)
        os.makedirs(ckpt_save_path + '/logdir', exist_ok=True)

        self.dry_run = dry_run
        self.save_ckpt_every = save_ckpt_every
        self.ckpt_save_path = ckpt_save_path
        self.writer = SummaryWriter(ckpt_save_path + f'/logdir/{model_name}_' + time.strftime("%Y_%m_%d-%H_%M_%S"))
        self.model_name = model_name
        self.use_coord_loss = use_coord_loss
        self.lambda_desc = lambda_desc
        self.lambda_boost_desc = lambda_boost_desc
        self.lambda_keypoint = lambda_keypoint
        self.lambda_normal = lambda_normal
        self.lambda_coord = lambda_coord
        self.lambda_geometry_consistency = lambda_geometry_consistency
        
        
    def generate_train_data(self):
        imgs1_t,imgs2_t=[],[]
        imgs1_np,imgs2_np=[],[]
        # norms0,norms1=[],[]
        positives_coarse=[]
        
        if self.use_coco:
                coco_imgs1, coco_imgs2, H1, H2 = coco_wrapper.make_batch(self.augmentor, 0.1)
                h_coarse, w_coarse = coco_imgs1[0].shape[-2] // 8, coco_imgs1[0].shape[-1] // 8
                _ , positives_coco_coarse = coco_wrapper.get_corresponding_pts(coco_imgs1, coco_imgs2, H1, H2, self.augmentor, h_coarse, w_coarse)
                coco_imgs1=coco_imgs1.mean(1,keepdim=True);coco_imgs2=coco_imgs2.mean(1,keepdim=True)
                imgs1_t.append(coco_imgs1);imgs2_t.append(coco_imgs2)
                positives_coarse += positives_coco_coarse
                    
        if self.use_megadepth:
            try:
                megadepth_data=next(self.megadepth_data_iter)
            except StopIteration:
                print('End of MD DATASET')
                self.megadepth_data_iter=iter(self.megadepth_dataloader)
                megadepth_data=next(self.megadepth_data_iter)
            if megadepth_data is not None:
                for k in megadepth_data.keys():
                    if isinstance(megadepth_data[k],torch.Tensor):
                        megadepth_data[k]=megadepth_data[k].to(self.dev)
                megadepth_imgs1_t,megadepth_imgs2_t=megadepth_data['image0'],megadepth_data['image1']
                megadepth_imgs1_t=megadepth_imgs1_t.mean(1,keepdim=True);megadepth_imgs2_t=megadepth_imgs2_t.mean(1,keepdim=True)
                imgs1_t.append(megadepth_imgs1_t);imgs2_t.append(megadepth_imgs2_t)
                megadepth_imgs1_np,megadepth_imgs2_np=megadepth_data['image0_np'],megadepth_data['image1_np']
                for np_idx in range(megadepth_imgs1_np.shape[0]):
                    img1_np,img2_np=megadepth_imgs1_np[np_idx].squeeze(0).cpu().numpy(),megadepth_imgs2_np[np_idx].squeeze(0).cpu().numpy()
                    imgs1_np.append(img1_np);imgs2_np.append(img2_np)
                positives_megadepth_coarse=megadepth_wrapper.spvs_coarse(megadepth_data,8)
                positives_coarse += positives_megadepth_coarse
                
        with torch.no_grad():
            imgs1_t=torch.cat(imgs1_t,dim=0)
            imgs2_t=torch.cat(imgs2_t,dim=0)
            
        return imgs1_t,imgs2_t,imgs1_np,imgs2_np,positives_coarse


    def train(self):
        self.net.train()

        with tqdm.tqdm(total=self.steps) as pbar:
            for i in range(self.steps):
                # import pdb;pdb.set_trace()
                imgs1_t,imgs2_t,imgs1_np,imgs2_np,positives_coarse=self.generate_train_data()

                #Check if batch is corrupted with too few correspondences
                is_corrupted = False
                for p in positives_coarse:
                    if len(p) < 30:
                        is_corrupted = True

                if is_corrupted:
                    continue

                # import pdb;pdb.set_trace()
                #Forward pass
                # start=time.perf_counter()
                feats1,kpts1,normals1,geom_aux1 = self.net.forward1(imgs1_t, return_geometry=True)
                feats2,kpts2,normals2,geom_aux2 = self.net.forward1(imgs2_t, return_geometry=True)
                
                coordinates,fb_coordinates=[],[]
                alike_kpts1,alike_kpts2=[],[]
                DA_normals1,DA_normals2=[],[]
                
                # import pdb;pdb.set_trace()
                
                fb_feats1,fb_feats2=[],[]
                for b in range(feats1.shape[0]):
                    feat1=feats1[b].permute(1,2,0).reshape(-1,feats1.shape[1])
                    feat2=feats2[b].permute(1,2,0).reshape(-1,feats2.shape[1])
                    
                    coordinate=self.net.fine_matcher(torch.cat([feat1,feat2],dim=-1))
                    coordinates.append(coordinate)
                    
                    fb_feat1=self.net.forward2(feats1[b].unsqueeze(0),kpts1[b].unsqueeze(0),normals1[b].unsqueeze(0))
                    fb_feat2=self.net.forward2(feats2[b].unsqueeze(0),kpts2[b].unsqueeze(0),normals2[b].unsqueeze(0))
                    
                    fb_coordinate=self.net.fine_matcher(torch.cat([fb_feat1,fb_feat2],dim=-1))
                    fb_coordinates.append(fb_coordinate)
                    
                    fb_feats1.append(fb_feat1.unsqueeze(0));fb_feats2.append(fb_feat2.unsqueeze(0))
                    
                    img1,img2=imgs1_t[b],imgs2_t[b]
                    img1=img1.permute(1,2,0).expand(-1,-1,3).cpu().numpy() * 255
                    img2=img2.permute(1,2,0).expand(-1,-1,3).cpu().numpy() * 255
                    alike_kpt1=torch.tensor(self.alike_net.extract_alike_kpts(img1),device=self.dev)
                    alike_kpt2=torch.tensor(self.alike_net.extract_alike_kpts(img2),device=self.dev)
                    alike_kpts1.append(alike_kpt1);alike_kpts2.append(alike_kpt2)
                
                # import pdb;pdb.set_trace()
                for b in range(len(imgs1_np)):
                    megadepth_depth1,megadepth_norm1=self.depth_net.extract(imgs1_np[b])
                    megadepth_depth2,megadepth_norm2=self.depth_net.extract(imgs2_np[b])
                    DA_normals1.append(megadepth_norm1);DA_normals2.append(megadepth_norm2)
                    
                # import pdb;pdb.set_trace()
                fb_feats1=torch.cat(fb_feats1,dim=0)
                fb_feats2=torch.cat(fb_feats2,dim=0)
                fb_feats1=fb_feats1.reshape(feats1.shape[0],feats1.shape[2],feats1.shape[3],-1).permute(0,3,1,2)
                fb_feats2=fb_feats2.reshape(feats2.shape[0],feats2.shape[2],feats2.shape[3],-1).permute(0,3,1,2)
                
                coordinates=torch.cat(coordinates,dim=0)
                coordinates=coordinates.reshape(feats1.shape[0],feats1.shape[2],feats1.shape[3],-1).permute(0,3,1,2)
                
                fb_coordinates=torch.cat(fb_coordinates,dim=0)
                fb_coordinates=fb_coordinates.reshape(feats1.shape[0],feats1.shape[2],feats1.shape[3],-1).permute(0,3,1,2)
                
                # end=time.perf_counter()
                # print(f"forward1 cost {end-start} seconds")

                loss_items = []

                # import pdb;pdb.set_trace()
                loss_info=self.loss_fn(
                    feats1,fb_feats1,kpts1,normals1,
                    feats2,fb_feats2,kpts2,normals2,
                    positives_coarse,
                    coordinates,fb_coordinates,
                    alike_kpts1,alike_kpts2,
                    DA_normals1,DA_normals2,
                    self.megadepth_batch_size,self.coco_batch_size)
                
                loss_descs,acc_coarse=loss_info['loss_descs'],loss_info['acc_coarse']
                loss_coordinates,acc_coordinates=loss_info['loss_coordinates'],loss_info['acc_coordinates']
                loss_fb_descs,acc_fb_coarse=loss_info['loss_fb_descs'],loss_info['acc_fb_coarse']
                loss_fb_coordinates,acc_fb_coordinates=loss_info['loss_fb_coordinates'],loss_info['acc_fb_coordinates']
                loss_kpts,acc_kpt=loss_info['loss_kpts'],loss_info['acc_kpt']
                loss_normals=loss_info['loss_normals']
                
                loss_terms = []
                if self.lambda_desc > 0:
                    loss_terms.append(self.lambda_desc * loss_descs)
                if self.lambda_boost_desc > 0:
                    loss_terms.append(self.lambda_boost_desc * loss_fb_descs)
                if self.lambda_keypoint > 0:
                    loss_terms.append(self.lambda_keypoint * loss_kpts)
                if self.lambda_normal > 0:
                    loss_terms.append(self.lambda_normal * loss_normals)
                if not loss_terms:
                    raise RuntimeError('At least one main loss weight must be positive.')
                loss = torch.stack(loss_terms).sum()
                
                if self.use_coord_loss and self.lambda_coord > 0:
                    loss = loss + self.lambda_coord * loss_fb_coordinates

                # nb_coarse = len(m1)
                # nb_coarse = len(fb_m1)
                loss_geom_consistency = geometry_consistency_loss(geom_aux1, geom_aux2)
                loss = loss + self.lambda_geometry_consistency * loss_geom_consistency
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite loss at step {i}: {loss.item()}')

                # Compute Backward Pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
                self.opt.step()
                self.opt.zero_grad()
                self.scheduler.step()

                # import pdb;pdb.set_trace()
                if (i+1) % self.save_ckpt_every == 0:
                    print('saving iter ', i+1)
                    torch.save(self.net.state_dict(), self.ckpt_save_path + f'/{self.model_name}_{i+1}.pth')

                pbar.set_description(
'Loss: {:.4f} \
loss_descs: {:.3f} acc_coarse: {:.3f} \
loss_coordinates: {:.3f} acc_coordinates: {:.3f} \
loss_fb_descs: {:.3f} acc_fb_coarse: {:.3f} \
loss_fb_coordinates: {:.3f} acc_fb_coordinates: {:.3f} \
loss_kpts: {:.3f} acc_kpts: {:.3f} \
loss_normals: {:.3f} \
loss_gcons: {:.4f}'.format( \
loss.item(), \
loss_descs.item(), acc_coarse, \
loss_coordinates.item(), acc_coordinates, \
loss_fb_descs.item(), acc_fb_coarse, \
loss_fb_coordinates.item(), acc_fb_coordinates, \
loss_kpts.item(), acc_kpt, \
loss_normals.item(), \
loss_geom_consistency.item()) )
                pbar.update(1)

                # Log metrics
                self.writer.add_scalar('Loss/total', loss.item(), i)
                self.writer.add_scalar('Accuracy/acc_coarse', acc_coarse, i)
                self.writer.add_scalar('Accuracy/acc_coordinates', acc_coordinates, i)
                self.writer.add_scalar('Accuracy/acc_fb_coarse', acc_fb_coarse, i)
                self.writer.add_scalar('Accuracy/acc_fb_coordinates', acc_fb_coordinates, i)
                self.writer.add_scalar('Loss/descs', loss_descs.item(), i)
                self.writer.add_scalar('Loss/coordinates', loss_coordinates.item(), i)
                self.writer.add_scalar('Loss/fb_descs', loss_fb_descs.item(), i)
                self.writer.add_scalar('Loss/fb_coordinates', loss_fb_coordinates.item(), i)
                self.writer.add_scalar('Loss/kpts', loss_kpts.item(), i)
                self.writer.add_scalar('Loss/normals', loss_normals.item(), i)
                self.writer.add_scalar('Loss/geometry_consistency', loss_geom_consistency.item(), i)



if __name__ == '__main__':
    
    setproctitle.setproctitle(args.name)

    trainer = Trainer(
        megadepth_root_path=args.megadepth_root_path, 
        use_megadepth=args.use_megadepth,
        megadepth_batch_size=args.megadepth_batch_size,
        coco_root_path=args.coco_root_path, 
        use_coco=args.use_coco,
        coco_batch_size=args.coco_batch_size,
        ckpt_save_path=args.ckpt_save_path,
        n_steps=args.n_steps,
        lr=args.lr,
        gamma_steplr=args.gamma_steplr,
        training_res=args.training_res,
        device_num=args.device_num,
        dry_run=args.dry_run,
        save_ckpt_every=args.save_ckpt_every,
        use_coord_loss=args.use_coord_loss,
        model_name=args.name,
        init_weight=args.init_weight,
        lr_backbone=args.lr_backbone,
        lr_heads=args.lr_heads,
        lr_geometry=args.lr_geometry,
        lr_feature_boost=args.lr_feature_boost,
        lambda_desc=args.lambda_desc,
        lambda_boost_desc=args.lambda_boost_desc,
        lambda_keypoint=args.lambda_keypoint,
        lambda_normal=args.lambda_normal,
        lambda_coord=args.lambda_coord,
        lambda_geometry_consistency=args.lambda_geometry_consistency,
        freeze_backbone=args.freeze_backbone,
        freeze_feature_booster=args.freeze_feature_booster,
        freeze_geometry=args.freeze_geometry,
        num_workers=args.num_workers,
    )

    #The most fun part
    trainer.train()
