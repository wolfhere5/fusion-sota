import os
import sys
from PIL import Image
import torchvision
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import cv2
import torch
from utils.utils import randflow, randflow_fixed, randrot, randfilp
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from natsort import natsorted
import kornia.utils as KU
from scipy import io
from utils.utils import RGB2YCrCb, YCbCr2RGB
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch")


def imsave(img, filename):
    img = img.squeeze().cpu()
    img = KU.tensor_to_image(img) * 255.
    cv2.imwrite(filename, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _candidate_dataset_roots(dataroot, dataset):
    roots = []
    if dataset:
        roots.append(os.path.join(dataroot, dataset))
    roots.append(dataroot)

    unique_roots = []
    seen = set()
    for root in roots:
        norm_root = os.path.normpath(root)
        if norm_root in seen:
            continue
        seen.add(norm_root)
        unique_roots.append(root)
    return unique_roots


def _resolve_pair_folders(dataroot, dataset, vis_name, ir_name):
    checked = []
    for root in _candidate_dataset_roots(dataroot, dataset):
        vis_folder = os.path.join(root, vis_name)
        ir_folder = os.path.join(root, ir_name)
        checked.append((vis_folder, ir_folder))
        if os.path.isdir(vis_folder) and os.path.isdir(ir_folder):
            return root, vis_folder, ir_folder

    checked_msg = ', '.join([f'({vis}, {ir})' for vis, ir in checked])
    raise FileNotFoundError(
        f'Could not find paired data folders for dataset "{dataset}". Checked: {checked_msg}')


def _resolve_test_folders(opts):
    if opts.dataset == 'PET-MRI':
        vis_name = 'PET'
        ir_name = 'MRI'
        warp_candidates = ['PET_warp']
    elif opts.dataset == 'RoadScene':
        vis_name = 'vi'
        ir_name = 'ir'
        warp_candidates = ['vi_warp']
    else:
        vis_name = 'vi'
        ir_name = 'ir'
        warp_candidates = []

    root, vis_folder, ir_folder = _resolve_pair_folders(
        opts.test_dataroot, opts.dataset, vis_name, ir_name)

    if getattr(opts, 'test_warp_folder', None):
        warp_candidates.insert(0, opts.test_warp_folder)
    for warp_name in ['irWarp', 'vi_warp', 'PET_warp']:
        if warp_name not in warp_candidates:
            warp_candidates.append(warp_name)

    checked = []
    for warp_name in warp_candidates:
        warp_folder = os.path.join(root, warp_name)
        checked.append(warp_folder)
        if os.path.isdir(warp_folder):
            if opts.test_moving_modal == 'auto':
                warp_modality = 'ir' if warp_name.lower().startswith('ir') else 'vi'
            else:
                warp_modality = opts.test_moving_modal
            return vis_folder, ir_folder, warp_folder, warp_modality

    checked_msg = ', '.join(checked)
    raise FileNotFoundError(
        f'Could not find warped test folder for dataset "{opts.dataset}". Checked: {checked_msg}')


def _resolve_generate_folders(opts):
    if opts.dataset == 'PET-MRI':
        vis_name = 'PET'
        ir_name = 'MRI'
        warp_name = 'PET_warp'
    else:
        vis_name = 'vi'
        ir_name = 'ir'
        warp_name = opts.test_warp_folder or 'vi_warp'

    root, vis_folder, ir_folder = _resolve_pair_folders(
        opts.test_dataroot, opts.dataset, vis_name, ir_name)
    flow_dir = os.path.join(root, 'flow/')
    warp_dir = os.path.join(root, warp_name + '/')
    return vis_folder, ir_folder, flow_dir, warp_dir

class Fusion_Data(torch.utils.data.Dataset):
    def __init__(self, opts):
        super(Fusion_Data, self).__init__()
        if opts.dataset == 'RoadScene':
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'vi', 'ir')
        elif opts.dataset == 'PET-MRI':
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'PET', 'MRI')
        else:
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'vi', 'ir')

        self.ir_list = sorted(os.listdir(self.ir_folder))
        self.vis_list = sorted(os.listdir(self.vis_folder))
        self.crop_h = opts.crop_h
        self.crop_w = opts.crop_w
        self.crop = torchvision.transforms.RandomCrop((self.crop_h, self.crop_w))

        # print('path of vi:', self.vis_folder)
        # print('path of ir:', self.ir_folder)
        # print('number of vi:', len(self.vis_list))
        # print('number of ir:', len(self.ir_list))
        # print('crop size:', (self.crop.size[0], self.crop.size[1]))

    def __getitem__(self, index):
        vis_path = os.path.join(self.vis_folder, self.vis_list[index])
        ir_path = os.path.join(self.ir_folder, self.ir_list[index])
        vis = self.imread(path=vis_path)
        ir = self.imread(path=ir_path)
        vis_Y, vi_Cb, vi_Cr = RGB2YCrCb(vis)
        ir_Y, ir_Cb, ir_Cr = RGB2YCrCb(ir)
        vis_ir = torch.cat([vis_Y, ir_Y, vi_Cb, vi_Cr], dim=1)
        if vis_ir.shape[-2] < self.crop_h or vis_ir.shape[-1] < self.crop_w:
            vis_ir = TF.resize(vis_ir, [self.crop_h, self.crop_w])
        patch = self.crop(vis_ir)
        vis_Y, ir_Y, vi_Cb, vi_Cr = torch.split(patch, [1, 1, 1, 1], dim=1)
        return ir_Y, vis_Y,vi_Cb, vi_Cr,self.vis_list[index]

    def __len__(self):
        return len(self.vis_list)

    @staticmethod
    def imread(path):
        img = Image.open(path).convert('RGB')
        im_ts = TF.to_tensor(img).unsqueeze(0)
        return im_ts


class Registration_Data(torch.utils.data.Dataset):
    def __init__(self, opts, crop=lambda x: x):
        super(Registration_Data, self).__init__()
        if opts.dataset == 'RoadScene':
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'vi', 'ir')
        elif opts.dataset == 'PET-MRI':
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'PET', 'MRI')
        else:
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'vi', 'ir')

        self.ir_list = sorted(os.listdir(self.ir_folder))
        self.vis_list = sorted(os.listdir(self.vis_folder))
        self.crop_h = opts.crop_h
        self.crop_w = opts.crop_w
        self.crop = torchvision.transforms.RandomCrop((self.crop_h, self.crop_w))
        self.opts = opts
        # print('path of vi:', self.vis_folder)
        # print('path of ir:', self.ir_folder)
        # print('number of vi:', len(self.vis_list))
        # print('number of ir:', len(self.ir_list))
        # print('crop size:', (self.crop.size[0], self.crop.size[1]))
    
    def set_epoch(self, epoch):
        self.epoch = epoch


    def __getitem__(self, index):
        vis_path = os.path.join(self.vis_folder, self.vis_list[index])
        ir_path = os.path.join(self.ir_folder, self.ir_list[index])

        assert os.path.basename(vis_path) == os.path.basename(
            ir_path), f"Mismatch ir:{os.path.basename(ir_path)} vi:{os.path.basename(vis_path)}."

        vis = self.imread(path=vis_path, flags=cv2.IMREAD_GRAYSCALE)
        ir = self.imread(path=ir_path, flags=cv2.IMREAD_GRAYSCALE)
        vis_ir = torch.cat([vis, ir], dim=1)

        if vis_ir.shape[-2] < self.crop_h or vis_ir.shape[-1] < self.crop_w:
            vis_ir = TF.resize(vis_ir, [self.crop_h, self.crop_w])

        if self.epoch <= 1500:
            flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
            vis_ir_warped_1 = F.grid_sample(vis_ir, flow_1, align_corners=False, mode='bilinear')
            patch = torch.cat([vis_ir,vis_ir_warped_1, disp_1.permute(0, 3, 1, 2), ], dim=1)
            patch = self.crop(patch)
            vis, ir, vis_warped_1, ir_warped_1, disp_1 = torch.split(patch, [3, 3, 3, 3, 2], dim=1)
            h, w = vis_ir.shape[2], vis_ir.shape[3]
            scale = (torch.FloatTensor([w, h]).unsqueeze(0).unsqueeze(0) - 1) / (
                torch.FloatTensor([self.crop_w, self.crop_h]).unsqueeze(0).unsqueeze(0) - 1)
            disp_1 = disp_1.permute(0, 2, 3, 1) * scale
        else:
            flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
            flow_2, disp_2, _ = randflow(vis_ir, 3, 0.03, 0.3)
            flow_3, disp_3, _ = randflow(vis_ir, 1, 0.01, 0.1)
            vis_ir_warped_1 = F.grid_sample(vis_ir, flow_1, align_corners=False, mode='bilinear')
            vis_ir_warped_2 = F.grid_sample(vis_ir, flow_2, align_corners=False, mode='bilinear')
            vis_ir_warped_3 = F.grid_sample(vis_ir, flow_3, align_corners=False, mode='bilinear')

            patch = torch.cat([vis_ir,vis_ir_warped_1, vis_ir_warped_2, vis_ir_warped_3,
                            disp_1.permute(0, 3, 1, 2), disp_2.permute(0, 3, 1, 2), disp_3.permute(0, 3, 1, 2)
                            ], dim=1)
            patch = self.crop(patch)

            vis, ir, vis_warped_1, ir_warped_1, vis_warped_2, ir_warped_2, vis_warped_3, ir_warped_3, \
            disp_1, disp_2, disp_3 = torch.split(patch, [3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2], dim=1)
            h, w = vis_ir.shape[2], vis_ir.shape[3]
            scale = (torch.FloatTensor([w, h]).unsqueeze(0).unsqueeze(0) - 1) / (
                torch.FloatTensor([self.crop_w, self.crop_h]).unsqueeze(0).unsqueeze(0) - 1)
            disp_1 = disp_1.permute(0, 2, 3, 1) * scale
            disp_2 = disp_2.permute(0, 2, 3, 1) * scale
            disp_3 = disp_3.permute(0, 2, 3, 1) * scale
        if self.epoch <= 1500:
            return vis, ir, vis_warped_1, ir_warped_1, disp_1
        else:
            return vis, ir, vis_warped_1, ir_warped_1, vis_warped_2, ir_warped_2, vis_warped_3, ir_warped_3, disp_1, disp_2, disp_3

    def __len__(self):
        return len(self.vis_list)

    @staticmethod
    def imread(path, flags=cv2.IMREAD_GRAYSCALE):
        img = Image.open(path).convert('RGB')
        im_ts = TF.to_tensor(img).unsqueeze(0)
        # resize_transform = transforms.Resize((300, 460))
        # im_ts = resize_transform(im_ts)
        return im_ts

class Registration_Data_v2(torch.utils.data.Dataset):
    def __init__(self, opts, crop=lambda x: x):
        super(Registration_Data_v2, self).__init__()
        if opts.dataset == 'RoadScene':
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'vi', 'ir')
        elif opts.dataset == 'PET-MRI':
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'PET', 'MRI')
        else:
            _, self.vis_folder, self.ir_folder = _resolve_pair_folders(
                opts.train_dataroot, opts.dataset, 'vi', 'ir')

        self.ir_list = sorted(os.listdir(self.ir_folder))
        self.vis_list = sorted(os.listdir(self.vis_folder))
        self.crop_h = opts.crop_h
        self.crop_w = opts.crop_w
        self.crop = torchvision.transforms.RandomCrop((self.crop_h, self.crop_w))
        self.opts = opts
        # print('path of vi:', self.vis_folder)
        # print('path of ir:', self.ir_folder)
        # print('number of vi:', len(self.vis_list))
        # print('number of ir:', len(self.ir_list))
        # print('crop size:', (self.crop.size[0], self.crop.size[1]))
    
    def set_epoch(self, epoch):
        self.epoch = epoch


    def __getitem__(self, index):
        vis_path = os.path.join(self.vis_folder, self.vis_list[index])
        ir_path = os.path.join(self.ir_folder, self.ir_list[index])

        assert os.path.basename(vis_path) == os.path.basename(
            ir_path), f"Mismatch ir:{os.path.basename(ir_path)} vi:{os.path.basename(vis_path)}."

        vis = self.imread(path=vis_path, flags=cv2.IMREAD_GRAYSCALE)
        ir = self.imread(path=ir_path, flags=cv2.IMREAD_GRAYSCALE)
        vis_ir = torch.cat([vis, ir], dim=1)

        if vis_ir.shape[-2] < self.crop_h or vis_ir.shape[-1] < self.crop_w:
            vis_ir = TF.resize(vis_ir, [self.crop_h, self.crop_w])

        if self.epoch <= 1500:
            flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
            vis_ir_warped_1 = F.grid_sample(vis_ir, flow_1, align_corners=False, mode='bilinear')
            patch = torch.cat([vis_ir,vis_ir_warped_1, disp_1.permute(0, 3, 1, 2), ], dim=1)
            patch = self.crop(patch)
            vis, ir, vis_warped_1, ir_warped_1, disp_1 = torch.split(patch, [3, 3, 3, 3, 2], dim=1)
            h, w = vis_ir.shape[2], vis_ir.shape[3]
            scale = (torch.FloatTensor([w, h]).unsqueeze(0).unsqueeze(0) - 1) / (
                torch.FloatTensor([self.crop_w, self.crop_h]).unsqueeze(0).unsqueeze(0) - 1)
            disp_1 = disp_1.permute(0, 2, 3, 1) * scale
        else:
            if self.epoch <= 1700:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_3, disp_3, _ = randflow(vis_ir, 4, 0.04, 0.5)
            elif 1700< self.epoch <= 1900:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 4, 0.04, 0.5)
                flow_3, disp_3, _ = randflow(vis_ir, 3, 0.04, 0.5)
            elif 1900< self.epoch <= 2100:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 3, 0.04, 0.5)
                flow_3, disp_3, _ = randflow(vis_ir, 3, 0.04, 0.5)
            elif 2100< self.epoch <= 2300:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 2.6, 0.04, 0.3)
                flow_3, disp_3, _ = randflow(vis_ir, 3, 0.04, 0.5)
            elif 2300< self.epoch <= 2500:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 3, 0.03, 0.5)
                flow_3, disp_3, _ = randflow(vis_ir, 2.4, 0.03, 0.5)
            elif 2500< self.epoch <= 2800:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 2.4, 0.03, 0.5)
                flow_3, disp_3, _ = randflow(vis_ir, 2, 0.025, 0.3)
            elif 2800< self.epoch <= 3100:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 2, 0.02, 0.2)
                flow_3, disp_3, _ = randflow(vis_ir, 1, 0.015, 0.1)
            elif 3100< self.epoch:
                flow_1, disp_1, _ = randflow(vis_ir, 5, 0.05, 0.5)
                flow_2, disp_2, _ = randflow(vis_ir, 1, 0.02, 0.2)
                flow_3, disp_3, _ = randflow(vis_ir, 1, 0.015, 0.1)

            vis_ir_warped_1 = F.grid_sample(vis_ir, flow_1, align_corners=False, mode='bilinear')
            vis_ir_warped_2 = F.grid_sample(vis_ir, flow_2, align_corners=False, mode='bilinear')
            vis_ir_warped_3 = F.grid_sample(vis_ir, flow_3, align_corners=False, mode='bilinear')

            patch = torch.cat([vis_ir,vis_ir_warped_1, vis_ir_warped_2, vis_ir_warped_3,
                            disp_1.permute(0, 3, 1, 2), disp_2.permute(0, 3, 1, 2), disp_3.permute(0, 3, 1, 2)
                            ], dim=1)
            patch = self.crop(patch)

            vis, ir, vis_warped_1, ir_warped_1, vis_warped_2, ir_warped_2, vis_warped_3, ir_warped_3, \
            disp_1, disp_2, disp_3 = torch.split(patch, [3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2], dim=1)
            h, w = vis_ir.shape[2], vis_ir.shape[3]
            scale = (torch.FloatTensor([w, h]).unsqueeze(0).unsqueeze(0) - 1) / (
                torch.FloatTensor([self.crop_w, self.crop_h]).unsqueeze(0).unsqueeze(0) - 1)
            disp_1 = disp_1.permute(0, 2, 3, 1) * scale
            disp_2 = disp_2.permute(0, 2, 3, 1) * scale
            disp_3 = disp_3.permute(0, 2, 3, 1) * scale
        if self.epoch <= 1500:
            return vis, ir, vis_warped_1, ir_warped_1, disp_1
        else:
            return vis, ir, vis_warped_1, ir_warped_1, vis_warped_2, ir_warped_2, vis_warped_3, ir_warped_3, disp_1, disp_2, disp_3

    def __len__(self):
        return len(self.vis_list)

    @staticmethod
    def imread(path, flags=cv2.IMREAD_GRAYSCALE):
        img = Image.open(path).convert('RGB')
        im_ts = TF.to_tensor(img).unsqueeze(0)
        # resize_transform = transforms.Resize((300, 460))
        # im_ts = resize_transform(im_ts)
        return im_ts


class TestData(torch.utils.data.Dataset):
    def __init__(self, opts):
        super(TestData, self).__init__()
        self.vis_folder, self.ir_folder, self.vis_warp_folder, self.warp_modality = _resolve_test_folders(opts)

        self.ir_list = sorted(os.listdir(self.ir_folder))

        # print('path of vi:', self.vis_folder)
        # print('path of ir:', self.ir_folder)

    def __getitem__(self, index):
        image_name = self.ir_list[index]
        vis_path = os.path.join(self.vis_folder, image_name)
        ir_path = os.path.join(self.ir_folder, image_name)
        vi_warp_path = os.path.join(self.vis_warp_folder, image_name)
        vis = self.imread(path=vis_path)
        ir = self.imread(path=ir_path)
        vi_warp = self.imread(path=vi_warp_path)
        return ir, vis, vi_warp, image_name

    def __len__(self):
        return len(self.ir_list)

    @staticmethod
    def imread(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        im_ts = KU.image_to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.).float()
        im_ts = im_ts.unsqueeze(0)
        return im_ts

class Generate_Reg_Data(torch.utils.data.Dataset):
    def __init__(self, opts, crop=False):
        super(Generate_Reg_Data, self).__init__()
        self.vis_folder, self.ir_folder, self.flow_dir, self.warp_dir = _resolve_generate_folders(opts)

        if not os.path.exists(self.flow_dir):
            os.makedirs(self.flow_dir)
        if not os.path.exists(self.warp_dir):
            os.makedirs(self.warp_dir)

        # self.crop = torchvision.transforms.RandomCrop(256)
        self.opts = opts
        self.vis_list = sorted(os.listdir(self.vis_folder))
        self.ir_list = sorted(os.listdir(self.ir_folder))
        assert len(self.vis_list) == len(self.ir_list), f"Inconsistency in the number of multi-modal images."

        # print('path of vi:', self.vis_folder)
        # print('path of ir:', self.ir_folder)
        # print('number of vi:', len(self.vis_list))
        # print('number of ir:', len(self.ir_list))
        # # print('crop size:', (self.crop.size[0], self.crop.size[1]))

    def __getitem__(self, index):
        vis_path = os.path.join(self.vis_folder, self.vis_list[index])
        ir_path = os.path.join(self.ir_folder, self.ir_list[index])

        vis = self.imread(path=vis_path, flags=cv2.IMREAD_GRAYSCALE)
        ir = self.imread(path=ir_path, flags=cv2.IMREAD_GRAYSCALE)
        vis_ir = torch.cat([vis, ir], dim=1)

        flow, disp, _ = randflow(vis_ir, 5, 0.05, 0.5) 
        vis_ir_warped = F.grid_sample(vis_ir, flow, align_corners=False, mode='bilinear')
        patch = torch.cat([vis_ir, vis_ir_warped, disp.permute(0, 3, 1, 2)], dim=1)
        vis, ir, vis_warped, ir_warped, disp = torch.split(patch, [3, 3, 3, 3, 2], dim=1)

        imsave(vis_warped.squeeze(0), self.warp_dir + self.vis_list[index])
        io.savemat(self.flow_dir + self.vis_list[index].replace('.png', '') + '.mat', {'flow': flow.detach().numpy()})

        return ir, vis, ir_warped, vis_warped, disp

    def __len__(self):
        return len(self.vis_list)

    @staticmethod
    def imread(path, flags=cv2.IMREAD_GRAYSCALE):
        img = Image.open(path).convert('RGB')
        im_ts = TF.to_tensor(img).unsqueeze(0)
        # resize_transform = transforms.Resize((300, 460))
        # im_ts = resize_transform(im_ts)
        return im_ts
